import type { Server } from "bun";
import { ConfigError, type T3LocalConfig } from "../config.ts";
import type { ServerSpawner } from "../adapters/inference-server.ts";
import {
  InferenceStartupError,
  SlotCoordinator,
  SwapQueueTimeoutError,
  type SlotLease,
} from "./lifecycle.ts";

export interface ProxyDaemonOptions {
  config: T3LocalConfig;
  spawner?: ServerSpawner;
  fetchImpl?: typeof fetch;
  pollIntervalMs?: number;
}

export interface ProxyDaemon {
  readonly url: string;
  readonly port: number;
  readonly coordinator: SlotCoordinator;
  readonly preloadPromise: Promise<void> | null;
  stop(): Promise<void>;
}

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailers",
  "transfer-encoding",
  "upgrade",
  "host",
  "content-length",
]);

function openAiErrorResponse(
  status: number,
  message: string,
  type: string,
  code: string,
  param: string | null = null,
): Response {
  return Response.json(
    {
      error: {
        message,
        type,
        param,
        code,
      },
    },
    { status },
  );
}

function filterHeaders(source: Headers): Headers {
  const filtered = new Headers();
  for (const [key, value] of source.entries()) {
    if (!HOP_BY_HOP_HEADERS.has(key.toLowerCase())) {
      filtered.set(key, value);
    }
  }
  return filtered;
}

function buildControlStatusPayload(
  config: T3LocalConfig,
  coordinator: SlotCoordinator,
) {
  return {
    ...coordinator.getStatus(),
    profiles: Object.keys(config.profiles),
  };
}

async function readJsonObject(
  request: Request,
): Promise<Record<string, unknown> | Response> {
  const rawBody = await request.text();
  let parsedBody: unknown;
  try {
    parsedBody = JSON.parse(rawBody);
  } catch {
    return openAiErrorResponse(
      400,
      "Request body must be valid JSON",
      "invalid_request_error",
      "invalid_json",
    );
  }

  if (
    typeof parsedBody !== "object" ||
    parsedBody === null ||
    Array.isArray(parsedBody)
  ) {
    return openAiErrorResponse(
      400,
      "Request body must be a JSON object",
      "invalid_request_error",
      "invalid_request",
    );
  }

  return parsedBody as Record<string, unknown>;
}

function controlStartupErrorResponse(
  error: unknown,
  modelId: string,
): Response {
  if (error instanceof SwapQueueTimeoutError) {
    return openAiErrorResponse(
      503,
      error.message,
      "server_error",
      "queue_timeout",
    );
  }
  const message =
    error instanceof InferenceStartupError
      ? error.message
      : `Failed to start Inference Server for '${modelId}'`;
  return openAiErrorResponse(
    502,
    message,
    "server_error",
    "server_startup_failed",
  );
}

async function handleControlLoad(
  request: Request,
  config: T3LocalConfig,
  coordinator: SlotCoordinator,
): Promise<Response> {
  const body = await readJsonObject(request);
  if (body instanceof Response) return body;

  const modelId = body.model;
  if (typeof modelId !== "string" || modelId.trim() === "") {
    return openAiErrorResponse(
      400,
      "Missing required 'model' field",
      "invalid_request_error",
      "missing_model",
      "model",
    );
  }

  const profile = config.profiles[modelId];
  if (!profile) {
    return openAiErrorResponse(
      404,
      `Unknown model '${modelId}'. Check your t3-local Launch Profiles.`,
      "invalid_request_error",
      "model_not_found",
      "model",
    );
  }

  try {
    await coordinator.load(profile);
  } catch (error) {
    return controlStartupErrorResponse(error, modelId);
  }

  return Response.json(buildControlStatusPayload(config, coordinator));
}

async function handleControlUnload(
  config: T3LocalConfig,
  coordinator: SlotCoordinator,
): Promise<Response> {
  try {
    await coordinator.unload();
  } catch (error) {
    return controlStartupErrorResponse(
      error,
      coordinator.currentProfileId ?? "active model",
    );
  }

  return Response.json(buildControlStatusPayload(config, coordinator));
}

async function handleControlPin(
  request: Request,
  config: T3LocalConfig,
  coordinator: SlotCoordinator,
): Promise<Response> {
  const body = await readJsonObject(request);
  if (body instanceof Response) return body;

  const pinned = body.pinned;
  if (typeof pinned !== "boolean") {
    return openAiErrorResponse(
      400,
      "Missing required boolean 'pinned' field",
      "invalid_request_error",
      "invalid_pinned",
      "pinned",
    );
  }

  coordinator.setPinned(pinned);
  return Response.json(buildControlStatusPayload(config, coordinator));
}

function buildModelsListPayload(config: T3LocalConfig) {
  const created = Math.floor(Date.now() / 1000);
  return {
    object: "list",
    data: Object.values(config.profiles).map((profile) => ({
      id: profile.id,
      object: "model",
      created,
      owned_by: "t3-local",
    })),
  };
}

function wrapUpstreamBodyWithLease(
  body: ReadableStream<Uint8Array>,
  lease: SlotLease,
  signal: AbortSignal,
): ReadableStream<Uint8Array> {
  const reader = body.getReader();

  const onAbort = () => {
    lease.release();
    void reader.cancel("Client aborted request").catch(() => {});
  };

  const cleanup = () => {
    signal.removeEventListener("abort", onAbort);
    lease.release();
  };

  if (signal.aborted) {
    onAbort();
  } else {
    signal.addEventListener("abort", onAbort, { once: true });
  }

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) {
          cleanup();
          controller.close();
          return;
        }
        controller.enqueue(value);
      } catch (error) {
        cleanup();
        controller.error(error);
      }
    },
    async cancel(reason) {
      cleanup();
      await reader.cancel(reason).catch(() => {});
    },
  });
}

async function handleChatCompletions(
  request: Request,
  config: T3LocalConfig,
  coordinator: SlotCoordinator,
  fetchImpl: typeof fetch,
): Promise<Response> {
  const rawBody = await request.text();
  let parsedBody: unknown;
  try {
    parsedBody = JSON.parse(rawBody);
  } catch {
    return openAiErrorResponse(
      400,
      "Request body must be valid JSON",
      "invalid_request_error",
      "invalid_json",
    );
  }

  if (
    typeof parsedBody !== "object" ||
    parsedBody === null ||
    Array.isArray(parsedBody)
  ) {
    return openAiErrorResponse(
      400,
      "Request body must be a JSON object",
      "invalid_request_error",
      "invalid_request",
    );
  }

  const modelId = (parsedBody as Record<string, unknown>).model;
  if (typeof modelId !== "string" || modelId.trim() === "") {
    return openAiErrorResponse(
      400,
      "Missing required 'model' field",
      "invalid_request_error",
      "missing_model",
      "model",
    );
  }

  const profile = config.profiles[modelId];
  if (!profile) {
    return openAiErrorResponse(
      404,
      `Unknown model '${modelId}'. Check your t3-local Launch Profiles.`,
      "invalid_request_error",
      "model_not_found",
      "model",
    );
  }

  let lease: SlotLease;
  try {
    lease = await coordinator.acquire(profile);
  } catch (error) {
    if (error instanceof SwapQueueTimeoutError) {
      return openAiErrorResponse(
        503,
        error.message,
        "server_error",
        "queue_timeout",
      );
    }
    const message =
      error instanceof InferenceStartupError
        ? error.message
        : `Failed to start Inference Server for '${modelId}'`;
    return openAiErrorResponse(
      502,
      message,
      "server_error",
      "server_startup_failed",
    );
  }

  if (request.signal.aborted) {
    lease.release();
    return openAiErrorResponse(
      502,
      "Client aborted request before upstream dispatch",
      "server_error",
      "client_aborted",
    );
  }

  const upstreamHeaders = filterHeaders(request.headers);
  if (!upstreamHeaders.has("content-type")) {
    upstreamHeaders.set("content-type", "application/json");
  }

  try {
    const upstreamResponse = await fetchImpl(
      `${lease.spec.baseUrl}/v1/chat/completions`,
      {
        method: "POST",
        headers: upstreamHeaders,
        body: rawBody,
        signal: request.signal,
      },
    );

    if (!upstreamResponse.body) {
      lease.release();
      return new Response(null, {
        status: upstreamResponse.status,
        statusText: upstreamResponse.statusText,
        headers: filterHeaders(upstreamResponse.headers),
      });
    }

    const wrappedBody = wrapUpstreamBodyWithLease(
      upstreamResponse.body,
      lease,
      request.signal,
    );

    return new Response(wrappedBody, {
      status: upstreamResponse.status,
      statusText: upstreamResponse.statusText,
      headers: filterHeaders(upstreamResponse.headers),
    });
  } catch (error) {
    lease.release();
    const message = error instanceof Error ? error.message : String(error);
    return openAiErrorResponse(
      502,
      `Upstream Inference Server request failed: ${message}`,
      "server_error",
      "upstream_error",
    );
  }
}

/**
 * Starts the OpenAI-compatible Proxy Daemon bound to the configured loopback host and port.
 */
export function startProxyDaemon(options: ProxyDaemonOptions): ProxyDaemon {
  const { config } = options;
  const fetchImpl = options.fetchImpl ?? fetch;

  const preloadProfile =
    config.daemon.preloadModel !== undefined
      ? config.profiles[config.daemon.preloadModel]
      : undefined;
  if (config.daemon.preloadModel !== undefined && !preloadProfile) {
    throw new ConfigError(
      `daemon.preloadModel "${config.daemon.preloadModel}" does not match any configured Launch Profile`,
    );
  }

  const coordinator = new SlotCoordinator({
    config,
    spawner: options.spawner,
    fetchImpl,
    pollIntervalMs: options.pollIntervalMs,
  });

  const server: Server<undefined> = Bun.serve({
    hostname: config.daemon.host,
    port: config.daemon.port,
    // Disable Bun's 10s idle timeout so long SSE model generations never drop mid-stream.
    idleTimeout: 0,
    async fetch(request) {
      const url = new URL(request.url);

      if (request.method === "GET" && url.pathname === "/health") {
        return Response.json({
          status: "ok",
          ...coordinator.getStatus(),
        });
      }

      if (request.method === "GET" && url.pathname === "/_t3-local/status") {
        return Response.json(buildControlStatusPayload(config, coordinator));
      }

      if (request.method === "POST" && url.pathname === "/_t3-local/load") {
        return handleControlLoad(request, config, coordinator);
      }

      if (request.method === "POST" && url.pathname === "/_t3-local/unload") {
        return handleControlUnload(config, coordinator);
      }

      if (request.method === "POST" && url.pathname === "/_t3-local/pin") {
        return handleControlPin(request, config, coordinator);
      }

      if (request.method === "GET" && url.pathname === "/v1/models") {
        return Response.json(buildModelsListPayload(config));
      }

      if (request.method === "POST" && url.pathname === "/v1/chat/completions") {
        return handleChatCompletions(request, config, coordinator, fetchImpl);
      }

      return openAiErrorResponse(
        404,
        `Unsupported route ${request.method} ${url.pathname}`,
        "invalid_request_error",
        "not_found",
      );
    },
  });

  let preloadPromise: Promise<void> | null = null;
  if (preloadProfile) {
    preloadPromise = coordinator.load(preloadProfile).then(() => undefined);
    preloadPromise.catch(() => {});
  }

  const boundPort = server.port ?? config.daemon.port;
  const url = `http://${config.daemon.host}:${boundPort}`;

  return {
    url,
    port: boundPort,
    coordinator,
    preloadPromise,
    async stop() {
      server.stop(true);
      await coordinator.shutdown();
    },
  };
}
