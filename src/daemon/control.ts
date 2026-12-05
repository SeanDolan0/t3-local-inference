import type { SlotStatus } from "./lifecycle.ts";

/** Slot status plus the Launch Profile IDs configured on the daemon. */
export interface ControlStatus extends SlotStatus {
  profiles: string[];
}

/** Raised when the Proxy Daemon responds with a non-2xx control response. */
export class ControlRequestError extends Error {
  readonly status: number;
  readonly code: string | null;

  constructor(message: string, status: number, code: string | null = null) {
    super(message);
    this.name = "ControlRequestError";
    this.status = status;
    this.code = code;
  }
}

/** Raised when the Proxy Daemon cannot be reached at all. */
export class ControlUnreachableError extends Error {
  readonly baseUrl: string;

  constructor(baseUrl: string, cause?: unknown) {
    super(
      `Proxy Daemon is unreachable at ${baseUrl}. Is 't3-local serve' running?`,
      { cause },
    );
    this.name = "ControlUnreachableError";
    this.baseUrl = baseUrl;
  }
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.replace(/\/+$/, "");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function requestJson<T>(
  baseUrl: string,
  path: string,
  init: RequestInit,
  fetchImpl: typeof fetch,
): Promise<T> {
  let response: Response;
  try {
    response = await fetchImpl(`${normalizeBaseUrl(baseUrl)}${path}`, init);
  } catch (error) {
    throw new ControlUnreachableError(baseUrl, error);
  }

  const rawBody = await response.text();
  let payload: unknown = null;
  if (rawBody.trim() !== "") {
    try {
      payload = JSON.parse(rawBody);
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    const errorPayload = isRecord(payload) && isRecord(payload.error)
      ? payload.error
      : null;
    const message =
      typeof errorPayload?.message === "string"
        ? errorPayload.message
        : `Proxy Daemon request failed with HTTP ${response.status}`;
    const code =
      typeof errorPayload?.code === "string" ? errorPayload.code : null;
    throw new ControlRequestError(message, response.status, code);
  }

  return payload as T;
}

/** Reads daemon state, queue state, and configured Launch Profile IDs. */
export function fetchControlStatus(
  baseUrl: string,
  fetchImpl: typeof fetch = fetch,
): Promise<ControlStatus> {
  return requestJson<ControlStatus>(
    baseUrl,
    "/_t3-local/status",
    { method: "GET" },
    fetchImpl,
  );
}

/** Warms or swaps the daemon to the given Launch Profile. */
export function loadControlModel(
  baseUrl: string,
  model: string,
  fetchImpl: typeof fetch = fetch,
): Promise<ControlStatus> {
  return requestJson<ControlStatus>(
    baseUrl,
    "/_t3-local/load",
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model }),
    },
    fetchImpl,
  );
}

/** Unloads the active Inference Server. */
export function unloadControlModel(
  baseUrl: string,
  fetchImpl: typeof fetch = fetch,
): Promise<ControlStatus> {
  return requestJson<ControlStatus>(
    baseUrl,
    "/_t3-local/unload",
    { method: "POST" },
    fetchImpl,
  );
}

/** Sets or clears the runtime pin that prevents idle auto-unloading. */
export function setControlPinned(
  baseUrl: string,
  pinned: boolean,
  fetchImpl: typeof fetch = fetch,
): Promise<ControlStatus> {
  return requestJson<ControlStatus>(
    baseUrl,
    "/_t3-local/pin",
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ pinned }),
    },
    fetchImpl,
  );
}
