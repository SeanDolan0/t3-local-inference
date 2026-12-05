import type { LaunchProfile, ThinkingOffMode } from "./config.ts";

/** Canonical Thinking Level order recognized by Pi (`@earendil-works/pi-ai`). */
export const PI_THINKING_LEVELS = [
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
] as const;

export type PiThinkingLevel = (typeof PI_THINKING_LEVELS)[number];

/**
 * Resolved Thinking Level policy for a Launch Profile, combining `thinking`
 * fields with legacy `compat.reasoningEffortMap` as a fallback.
 */
export interface EffectiveThinkingPolicy {
  mode?: string;
  efforts?: string[];
  defaultLevel?: string;
  effortMap?: Record<string, string>;
  offMode: ThinkingOffMode;
}

/**
 * Merges `compat.reasoningEffortMap` and `thinking.effortMap`, giving
 * `thinking.effortMap` precedence when both define a key.
 */
export function resolveEffortMap(
  profile: LaunchProfile,
): Record<string, string> | undefined {
  const compatMap = profile.compat?.reasoningEffortMap;
  const thinkingMap = profile.thinking?.effortMap;
  if (!compatMap && !thinkingMap) return undefined;
  return {
    ...(compatMap ?? {}),
    ...(thinkingMap ?? {}),
  };
}

/**
 * Resolves the effective Thinking Level policy for a Launch Profile, or returns
 * null when neither `thinking` nor `compat.reasoningEffortMap` is configured.
 */
export function resolveThinkingPolicy(
  profile: LaunchProfile,
): EffectiveThinkingPolicy | null {
  const thinking = profile.thinking;
  const effortMap = resolveEffortMap(profile);
  if (!thinking && !effortMap) return null;

  return {
    ...(thinking?.mode !== undefined ? { mode: thinking.mode } : {}),
    ...(thinking?.efforts !== undefined ? { efforts: [...thinking.efforts] } : {}),
    ...(thinking?.defaultLevel !== undefined
      ? { defaultLevel: thinking.defaultLevel }
      : {}),
    ...(effortMap ? { effortMap } : {}),
    offMode: thinking?.offMode ?? "reasoning_effort",
  };
}

/**
 * Builds Pi's model-level `thinkingLevelMap`.
 *
 * When `thinking.efforts` is defined, every omitted default Pi level (including
 * `off`, `minimal`, `low`, `medium`, and `high`) is mapped to `null` so Pi and
 * T3 Code hide it, while supported levels (including opt-in `xhigh`/`max`) are
 * mapped to their wire values. When only an `effortMap` is configured, its
 * string mappings are emitted directly for backwards compatibility.
 */
export function buildPiThinkingLevelMap(
  profile: LaunchProfile,
): Record<string, string | null> | undefined {
  if (profile.reasoning === false) return undefined;

  const policy = resolveThinkingPolicy(profile);
  if (!policy) return undefined;

  const map = policy.effortMap;
  if (policy.efforts !== undefined) {
    const allowed = new Set(policy.efforts);
    const result: Record<string, string | null> = {};
    for (const level of PI_THINKING_LEVELS) {
      if (allowed.has(level)) {
        result[level] = map?.[level] ?? level;
      } else if (level !== "xhigh" && level !== "max") {
        result[level] = null;
      }
    }
    return result;
  }

  if (map && Object.keys(map).length > 0) {
    return { ...map };
  }

  return undefined;
}

/**
 * Builds OpenCode `variants` from `thinking.efforts`, replacing OpenCode's
 * hardcoded `low` / `medium` / `high` fallback on custom OpenAI-compatible models.
 */
export function buildOpenCodeVariants(
  profile: LaunchProfile,
): Record<string, { reasoningEffort: string }> | undefined {
  if (profile.reasoning === false) return undefined;
  const policy = resolveThinkingPolicy(profile);
  if (!policy?.efforts || policy.efforts.length === 0) return undefined;

  const variants: Record<string, { reasoningEffort: string }> = {};
  for (const level of policy.efforts) {
    variants[level] = {
      reasoningEffort: policy.effortMap?.[level] ?? level,
    };
  }
  return variants;
}

function nearestSupportedEffort(
  requested: string,
  efforts: readonly string[],
): string | undefined {
  if (efforts.length === 0) return undefined;
  const order = PI_THINKING_LEVELS as readonly string[];
  const reqIdx = order.indexOf(requested);
  if (reqIdx === -1) return efforts[0];

  let best: string | undefined;
  let bestDist = Number.POSITIVE_INFINITY;
  for (const candidate of efforts) {
    const candIdx = order.indexOf(candidate);
    if (candIdx === -1) continue;
    const dist = Math.abs(candIdx - reqIdx);
    // Prefer higher level on ties (e.g. medium -> high rather than low).
    if (dist < bestDist || (dist === bestDist && candIdx > reqIdx)) {
      best = candidate;
      bestDist = dist;
    }
  }
  return best ?? efforts[0];
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Normalizes an incoming `/v1/chat/completions` request body against the
 * target Launch Profile's Thinking Level policy. Returns the original raw string
 * when no mutation is needed.
 */
export function normalizeChatCompletionsThinking(
  rawBody: string,
  body: Record<string, unknown>,
  profile: LaunchProfile,
): string {
  const policy = resolveThinkingPolicy(profile);
  if (!policy) return rawBody;

  const incoming =
    typeof body.reasoning_effort === "string" && body.reasoning_effort.trim() !== ""
      ? body.reasoning_effort
      : undefined;

  let resolvedLevel: string | undefined;
  let effectiveWire: string | undefined;

  if (incoming !== undefined) {
    if (policy.effortMap && policy.effortMap[incoming] !== undefined) {
      resolvedLevel = incoming;
      effectiveWire = policy.effortMap[incoming];
    } else if (policy.efforts && policy.efforts.includes(incoming)) {
      resolvedLevel = incoming;
      effectiveWire = incoming;
    } else if (policy.efforts && policy.efforts.length > 0) {
      const fallback =
        policy.defaultLevel ?? nearestSupportedEffort(incoming, policy.efforts);
      if (fallback !== undefined) {
        resolvedLevel = fallback;
        effectiveWire = policy.effortMap?.[fallback] ?? fallback;
      }
    } else if (policy.defaultLevel !== undefined) {
      // No explicit efforts list; leave unknown level untouched unless mapped.
      effectiveWire = incoming;
    } else {
      return rawBody;
    }
  } else if (policy.defaultLevel !== undefined) {
    const hasExplicitToggle =
      body.enable_thinking !== undefined ||
      (isPlainRecord(body.chat_template_kwargs) &&
        body.chat_template_kwargs.enable_thinking !== undefined);
    if (hasExplicitToggle) return rawBody;
    resolvedLevel = policy.defaultLevel;
    effectiveWire = policy.effortMap?.[policy.defaultLevel] ?? policy.defaultLevel;
  } else {
    return rawBody;
  }

  if (effectiveWire === undefined) return rawBody;

  const isOff = resolvedLevel === "off" || effectiveWire === "off";
  if (isOff && policy.offMode === "enable_thinking") {
    const next: Record<string, unknown> = { ...body, enable_thinking: false };
    delete next.reasoning_effort;
    return JSON.stringify(next);
  }

  if (isOff && policy.offMode === "chat_template_kwargs") {
    const existingKwargs = isPlainRecord(body.chat_template_kwargs)
      ? body.chat_template_kwargs
      : {};
    const next: Record<string, unknown> = {
      ...body,
      chat_template_kwargs: {
        ...existingKwargs,
        enable_thinking: false,
      },
    };
    delete next.reasoning_effort;
    return JSON.stringify(next);
  }

  if (incoming === effectiveWire) return rawBody;
  return JSON.stringify({ ...body, reasoning_effort: effectiveWire });
}
