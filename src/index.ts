
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import {
  type ExtensionAPI,
  type ExtensionContext,
  convertToLlm,
  getAgentDir,
} from "@earendil-works/pi-coding-agent";
import { LangfuseSpanProcessor } from "@langfuse/otel";
import {
  type LangfuseSpan,
  type LangfuseGeneration,
  LangfuseOtelSpanAttributes,
  type LangfuseTool,
  setLangfuseTracerProvider,
  startObservation,
} from "@langfuse/tracing";
import { type SpanContext, TraceFlags } from "@opentelemetry/api";
import { defaultResource, detectResources, envDetector } from "@opentelemetry/resources";
import { AlwaysOnSampler, NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

const EXTENSION_NAME = "@langfuse/pi-observability-plugin";
const EXTENSION_VERSION = "0.1.2";
const ROOT_OBSERVATION_NAME = "Conversational Turn";
const SUBAGENT_ROOT_OBSERVATION_NAME = "Subagent Turn";
const TRACE_NAME = "Pi Turn";
const GENERATION_PREFIX = "LLM Call";
const TOOL_PREFIX = "Tool:";
const COMPACTION_OBSERVATION_NAME = "Compaction";
const BRANCH_SUMMARY_OBSERVATION_NAME = "Branch Summary";
const TOOL_USAGE_OBSERVATION_NAME = "Tool LLM Usage";
const BASE_TAGS = ["pi"];

const ENV_TRACEPARENT = "LANGFUSE_PI_TRACEPARENT";
const ENV_PARENT_TRACE_ID = "LANGFUSE_PI_PARENT_TRACE_ID";
const ENV_PARENT_SPAN_ID = "LANGFUSE_PI_PARENT_SPAN_ID";
const ENV_PARENT_SESSION_ID = "LANGFUSE_PI_PARENT_SESSION_ID";
const ENV_PARENT_DEPTH = "LANGFUSE_PI_PARENT_DEPTH";
const ENV_PARENT_EXTERNAL_TRACE = "LANGFUSE_PI_PARENT_EXTERNAL_TRACE";

const HEX_TRACE_ID = /^[0-9a-f]{32}$/;
const HEX_SPAN_ID = /^[0-9a-f]{16}$/;

const isUsableTraceId = (v: string | undefined): v is string =>
  !!v && HEX_TRACE_ID.test(v) && !/^0+$/.test(v);
const isUsableSpanId = (v: string | undefined): v is string =>
  !!v && HEX_SPAN_ID.test(v) && !/^0+$/.test(v);

const TRACEPARENT = /^(?!ff)([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?$/;

export function parseTraceparent(value: string): { traceId: string; spanId: string } | undefined {
  const match = TRACEPARENT.exec(value.trim().toLowerCase());
  if (!match) return undefined;
  const [, version, traceId, spanId, , trailing] = match;
  if (version === "00" && trailing) return undefined;
  if (!isUsableTraceId(traceId) || !isUsableSpanId(spanId)) return undefined;
  return { traceId, spanId };
}

export interface InheritedParent {
  spanContext: SpanContext;
  sessionId?: string;
  depth: number;
  source: "subagent" | "attached";
  externalTrace: boolean;
}

export function readInheritedParent(env: NodeJS.ProcessEnv = process.env): InheritedParent | undefined {
  const parent = readParentIds(env);
  if (!parent) return undefined;
  const depth = Number(env[ENV_PARENT_DEPTH] ?? "0");
  return {
    spanContext: {
      traceId: parent.traceId,
      spanId: parent.spanId,
      traceFlags: TraceFlags.SAMPLED,
      isRemote: true,
    },
    sessionId: env[ENV_PARENT_SESSION_ID]?.trim() || undefined,
    depth: Number.isFinite(depth) && depth > 0 ? depth : 0,
    source: parent.source,
    externalTrace: parent.source === "attached" || env[ENV_PARENT_EXTERNAL_TRACE] === "1",
  };
}

type ParentIds = { traceId: string; spanId: string; source: "subagent" | "attached" };

function readParentIds(env: NodeJS.ProcessEnv): ParentIds | undefined {
  const raw = env[ENV_TRACEPARENT]?.trim();
  if (raw) {
    const parsed = parseTraceparent(raw);
    if (parsed) return { ...parsed, source: "attached" };
    console.error(`[pi-langfuse] Ignoring malformed ${ENV_TRACEPARENT}: ${JSON.stringify(raw)}`);
  }
  const traceId = env[ENV_PARENT_TRACE_ID]?.trim().toLowerCase();
  const spanId = env[ENV_PARENT_SPAN_ID]?.trim().toLowerCase();
  if (!traceId && !spanId) return undefined;
  if (!isUsableTraceId(traceId) || !isUsableSpanId(spanId)) return undefined;
  return { traceId, spanId, source: "subagent" };
}

// ---------------------------------------------------------------------------
// Trace name
// ---------------------------------------------------------------------------

export type TraceNameFields = Partial<Record<"project" | "repo" | "branch" | "worktree", string>>;

export const GIT_LOCATION_ARGS = [
  "rev-parse",
  "--path-format=absolute",
  "--git-dir",
  "--git-common-dir",
  "--show-toplevel",
];

/**
 * Read `git rev-parse` output for GIT_LOCATION_ARGS. {repo} is the main
 * repository folder, the same in every linked worktree; {worktree} is the
 * linked worktree folder and stays empty in the main checkout.
 */
export function parseGitLocation(stdout: string): TraceNameFields {
  const [gitDir, commonDir, toplevel] = stdout.trim().split("\n").map((line) => line.trim());
  if (!gitDir || !commonDir || !toplevel) return {};
  // Main checkout or submodule: the checkout itself names the repository.
  if (gitDir === commonDir) return { repo: basename(toplevel), worktree: "" };
  // Linked worktree: name the repository that owns the shared git dir.
  const repo =
    basename(commonDir) === ".git" ? basename(dirname(commonDir)) : basename(commonDir).replace(/\.git$/, "");
  return { repo, worktree: basename(toplevel) };
}

/** Render a trace name template; unknown placeholders render empty. */
export function renderTraceName(template: string, fields: TraceNameFields): string {
  const name = template
    .replace(/\{(\w+)\}/g, (_match, key: string) =>
      Object.hasOwn(fields, key) ? (fields[key as keyof TraceNameFields] ?? "") : "",
    )
    .trim();
  return name || TRACE_NAME;
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

export interface LangfuseConfig {
  publicKey: string;
  secretKey: string;
  baseUrl: string;
  userId?: string;
  environment?: string;
  release?: string;
  traceName?: string;
  mediaUploadEnabled: boolean;
}

type ConfigFile = Partial<Record<keyof LangfuseConfig | "publicKeyFile" | "secretKeyFile", unknown>>;

/**
 * Resolves the config from env vars first, then `<agent-dir>/langfuse.json`.
 * The file can name key files (`publicKeyFile`, `secretKeyFile`) instead of
 * holding keys inline, so secrets never need to live in env vars or in the
 * file itself. Problems that disable tracing are pushed onto `problems`.
 */
export function loadConfig(problems: string[] = []): LangfuseConfig | undefined {
  // Kill switch: wins over both env keys and the config file.
  if ((process.env.LANGFUSE_TRACING_ENABLED ?? "").trim().toLowerCase() === "false") {
    return undefined;
  }
  const agentDir = getAgentDir();
  const file = readConfigFile(agentDir);
  const asTrimmedString = (v: unknown): string | undefined =>
    typeof v === "string" && v.trim() ? v.trim() : undefined;
  const fromKeyFile = (field: "publicKeyFile" | "secretKeyFile"): string | undefined => {
    const path = asTrimmedString(file[field]);
    if (!path) return undefined;
    const key = readKeyFile(path, agentDir);
    if (!key) problems.push(`${field} unreadable`);
    return key;
  };

  const publicKey =
    process.env.LANGFUSE_PUBLIC_KEY?.trim() || asTrimmedString(file.publicKey) || fromKeyFile("publicKeyFile");
  const secretKey =
    process.env.LANGFUSE_SECRET_KEY?.trim() || asTrimmedString(file.secretKey) || fromKeyFile("secretKeyFile");
  if (!publicKey || !secretKey) return undefined;
  const baseUrl =
    process.env.LANGFUSE_BASE_URL?.trim() ||
    process.env.LANGFUSE_HOST?.trim() ||
    asTrimmedString(file.baseUrl) ||
    "https://cloud.langfuse.com";
  const mediaUploadEnv = process.env.LANGFUSE_MEDIA_UPLOAD_ENABLED?.trim().toLowerCase();
  return {
    publicKey,
    secretKey,
    baseUrl: baseUrl.replace(/\/$/, ""),
    userId: process.env.LANGFUSE_USER_ID?.trim() || asTrimmedString(file.userId),
    environment: process.env.LANGFUSE_TRACING_ENVIRONMENT?.trim() || asTrimmedString(file.environment),
    release: process.env.LANGFUSE_RELEASE?.trim() || asTrimmedString(file.release),
    traceName: process.env.PI_LANGFUSE_TRACE_NAME?.trim() || asTrimmedString(file.traceName),
    mediaUploadEnabled: mediaUploadEnv
      ? !["false", "0"].includes(mediaUploadEnv)
      : file.mediaUploadEnabled !== false,
  };
}

function readConfigFile(agentDir: string): ConfigFile {
  try {
    const path = join(agentDir, "langfuse.json");
    if (!existsSync(path)) return {};
    const parsed: unknown = JSON.parse(readFileSync(path, "utf8"));
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch (error) {
    console.error(
      `[pi-langfuse] Ignoring unreadable langfuse.json: ${(error as Error).message}`,
    );
    return {};
  }
}

// `~` expands to the home dir; relative paths resolve against the agent dir.
function readKeyFile(path: string, agentDir: string): string | undefined {
  const expanded = path === "~" || path.startsWith("~/") ? join(homedir(), path.slice(1)) : path;
  const resolved = resolve(agentDir, expanded);
  try {
    const key = readFileSync(resolved, "utf8").trim();
    if (key) return key;
    console.error(`[pi-langfuse] Key file is empty: ${resolved}`);
  } catch (error) {
    console.error(
      `[pi-langfuse] Cannot read key file ${resolved}: ${(error as NodeJS.ErrnoException).code ?? (error as Error).message}`,
    );
  }
  return undefined;
}

// ---------------------------------------------------------------------------
// Payload helpers
// ---------------------------------------------------------------------------

const SECRET_REDACTION_MARK = "[redacted-langfuse-secret]";
const CYCLE_MARK = "[circular-ref]";
const LANGFUSE_KEY_TOKEN = String.raw`\b[sp]k-lf-[\w-]+\b`;

function escapeRegExpLiteral(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function createSecretRedactor(...extraSecrets: string[]): (value: unknown) => unknown {
  const alternatives = extraSecrets.filter((s) => s.length > 0).map(escapeRegExpLiteral);
  alternatives.push(LANGFUSE_KEY_TOKEN);
  const pattern = new RegExp(alternatives.join("|"), "g");
  const walk = (value: unknown, ancestors: readonly object[]): unknown => {
    if (typeof value === "string") return value.replace(pattern, SECRET_REDACTION_MARK);
    if (value === null || typeof value !== "object") return value;
    if (ancestors.includes(value)) return CYCLE_MARK;
    const chain = [...ancestors, value];
    if (Array.isArray(value)) {
      const items: unknown[] = [];
      for (const item of value) items.push(walk(item, chain));
      return items;
    }
    const fields: Record<string, unknown> = {};
    for (const [key, field] of Object.entries(value)) {
      Object.defineProperty(fields, key, {
        value: walk(field, chain),
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    return fields;
  };
  return (value) => walk(value, []);
}

const redactLangfuseKeys = createSecretRedactor();

export function readSystemPrompt(ctx: { getSystemPrompt?: () => string | undefined }): string | undefined {
  let raw: unknown;
  try {
    raw = ctx.getSystemPrompt?.();
  } catch {
    return undefined;
  }
  if (typeof raw !== "string" || !raw.trim()) return undefined;
  return redactLangfuseKeys(raw) as string;
}

export function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((p): p is { type: string; text: string } => !!p && typeof p === "object" && (p as { type?: string }).type === "text")
    .map((p) => p.text)
    .join("");
}

export function extractToolCalls(content: unknown): ChatMlToolCall[] {
  if (!Array.isArray(content)) return [];
  return content
    .filter((p): p is { type: string; id: string; name: string } => !!p && typeof p === "object" && (p as { type?: string }).type === "toolCall")
    .map((p) => ({ id: p.id, type: "function" as const, function: { name: p.name } }));
}

export interface ToolDefinitionInput {
  name: string;
  description?: string;
  parameters?: unknown;
}

export function activeToolDefinitions(
  pi: Pick<ExtensionAPI, "getAllTools" | "getActiveTools">,
): ToolDefinitionInput[] {
  try {
    const registry = new Map((pi.getAllTools?.() ?? []).map((tool) => [tool.name, tool]));
    const out: ToolDefinitionInput[] = [];
    const seen = new Set<string>();
    for (const name of pi.getActiveTools?.() ?? []) {
      const tool = registry.get(name);
      if (!tool || seen.has(name)) continue;
      seen.add(name);
      out.push({ name: tool.name, description: tool.description, parameters: tool.parameters });
    }
    return out;
  } catch {
    return [];
  }
}

export function attachToolDefinitions(input: unknown, tools: ToolDefinitionInput[]): unknown {
  if (!tools.length || !Array.isArray(input)) return input;
  const [first, ...rest] = input;
  return first && typeof first === "object" ? [{ ...first, tools }, ...rest] : input;
}

export interface PiImagePart {
  type: "image";
  data: string;
  mimeType: string;
}

export function extractImages(content: unknown): PiImagePart[] {
  if (!Array.isArray(content)) return [];
  return content.filter(
    (p): p is PiImagePart =>
      !!p &&
      typeof p === "object" &&
      (p as { type?: string }).type === "image" &&
      typeof (p as { data?: unknown }).data === "string" &&
      typeof (p as { mimeType?: unknown }).mimeType === "string",
  );
}

export function describeImage(image: { type?: unknown; data?: unknown; mimeType?: unknown }): string {
  const mime = typeof image.mimeType === "string" && image.mimeType ? image.mimeType : "unknown type";
  if (typeof image.data !== "string" || !image.data) return `[image ${mime}]`;
  const kb = Math.floor((image.data.length * 3) / 4 / 1024);
  return `[image ${mime} ~${kb}KB]`;
}

export function renderContentWithImageMarkers(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((p) => {
      if (!p || typeof p !== "object") return "";
      const part = p as { type?: string; text?: string };
      if (part.type === "text") return typeof part.text === "string" ? part.text : "";
      if (part.type === "image") return describeImage(part as { data?: unknown; mimeType?: unknown });
      return "";
    })
    .filter(Boolean)
    .join("\n");
}

export type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

/**
 * pi hands us raw base64. The processor detects media with
 * `/data:[^;]+;base64,[A-Za-z0-9+/]+=*​/`, which silently matches a *prefix* of
 * anything else and uploads that as a corrupt file.
 */
export function toDataUri(image: PiImagePart): string | undefined {
  const data = image.data.replace(/\s+/g, "");
  if (!data || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) return undefined;
  if (!image.mimeType || image.mimeType.includes(";")) return undefined;
  return `data:${image.mimeType};base64,${data}`;
}

export function toMultimodalContent(
  text: string,
  images: readonly PiImagePart[] | undefined,
): string | ContentPart[] {
  const urls = (images ?? []).map(toDataUri).filter((url): url is string => !!url);
  if (!urls.length) return text;
  return [
    ...(text ? [{ type: "text" as const, text }] : []),
    ...urls.map((url) => ({ type: "image_url" as const, image_url: { url } })),
  ];
}

const MAX_TOKENS_KEYS = ["max_tokens", "max_completion_tokens", "max_output_tokens", "maxOutputTokens", "maxTokens"];
const MAX_PARAM_CHARS = 200;
const THINKING_BUDGET_KEYS = [
  "thinking_token_budget",
  "thinking_budget",
  "thinking_budget_tokens",
  "budget_tokens",
  "thinkingBudget",
];

function findNumber(bag: unknown, keys: string[], depth = 2): number | undefined {
  if (!bag || typeof bag !== "object" || Array.isArray(bag)) return undefined;
  const record = bag as Record<string, unknown>;
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isInteger(value) && value > 0) return value;
  }
  if (depth === 0) return undefined;
  for (const value of Object.values(record)) {
    const found = findNumber(value, keys, depth - 1);
    if (found !== undefined) return found;
  }
  return undefined;
}

function pickCacheRetention(payload: unknown): string | undefined {
  const bag = payload as Record<string, unknown> | undefined;
  const flat = bag?.prompt_cache_retention;
  if (typeof flat === "string") return flat;
  const system = bag?.system;
  if (!Array.isArray(system)) return undefined;
  for (const block of system) {
    const ttl = (block as { cache_control?: { ttl?: unknown } } | undefined)?.cache_control?.ttl;
    if (typeof ttl === "string") return ttl;
  }
  return undefined;
}

function pickToolChoice(payload: unknown): string | undefined {
  const value = (payload as Record<string, unknown> | undefined)?.tool_choice;
  if (typeof value === "string") return value;
  const type = (value as { type?: unknown } | undefined)?.type;
  return typeof type === "string" ? type : undefined;
}

export function extractModelParameters(
  payload: unknown,
  model: { reasoning?: boolean; samplingParams?: Record<string, unknown> } | undefined,
  thinkingLevel?: string,
): Record<string, string | number> | undefined {
  const out: Record<string, string | number> = {};
  try {
    const maxTokens = findNumber(payload, MAX_TOKENS_KEYS);
    if (maxTokens !== undefined) out.max_tokens = maxTokens;
    if (model?.reasoning && thinkingLevel && thinkingLevel !== "off") out.thinking_level = thinkingLevel;
    const thinkingBudget = findNumber(payload, THINKING_BUDGET_KEYS);
    if (thinkingBudget !== undefined) out.thinking_budget_tokens = thinkingBudget;
    const cacheRetention = pickCacheRetention(payload);
    if (cacheRetention !== undefined) out.prompt_cache_retention = cacheRetention;
    const serviceTier = (payload as Record<string, unknown> | undefined)?.service_tier;
    if (typeof serviceTier === "string") out.service_tier = serviceTier;
    const toolChoice = pickToolChoice(payload);
    if (toolChoice !== undefined) out.tool_choice = toolChoice;
    for (const key of Object.keys(model?.samplingParams ?? {})) {
      const value = (payload as Record<string, unknown> | undefined)?.[key];
      if (value === undefined) continue;
      if (typeof value === "number") out[key] = value;
      else {
        const text = typeof value === "string" ? value : JSON.stringify(value);
        if (text !== undefined && text.length <= MAX_PARAM_CHARS) out[key] = text;
      }
    }
  } catch {}
  return Object.keys(out).length ? out : undefined;
}

type PiAgentMessages = Parameters<typeof convertToLlm>[0];

export interface ChatMlToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments?: string };
}

export interface ChatMlThinkingPart {
  type: "thinking";
  content: string;
  redacted?: true;
}

export type ChatMlMessage =
  | { role: "user"; content: string }
  | {
      role: "assistant";
      content?: string;
      thinking?: ChatMlThinkingPart[];
      tool_calls?: ChatMlToolCall[];
    }
  | { role: "tool"; tool_call_id: string; name: string; content: string; is_error?: true };

export function markDataUris(text: string): string {
  return text.replace(
    /data:[^;,]{0,100};base64,[A-Za-z0-9+/]+=*/g,
    (uri) => `[data uri ~${Math.floor((uri.length * 3) / 4 / 1024)}KB]`,
  );
}

function renderHistoryContent(content: unknown): string {
  return typeof content === "string" || Array.isArray(content)
    ? renderContentWithImageMarkers(content)
    : safeStringify(content);
}

function historyToolCalls(content: unknown): ChatMlToolCall[] {
  if (!Array.isArray(content)) return [];
  return content
    .filter(
      (p): p is { type: string; id: string; name: string; arguments?: unknown } =>
        !!p && typeof p === "object" && (p as { type?: string }).type === "toolCall",
    )
    .map((part) => {
      const args = safeStringify(redactLangfuseKeys(part.arguments));
      return {
        id: part.id,
        type: "function" as const,
        function: {
          name: part.name,
          ...(args ? { arguments: markDataUris(args) } : {}),
        },
      };
    });
}

export function extractThinking(content: unknown): ChatMlThinkingPart[] {
  if (!Array.isArray(content)) return [];
  const parts: ChatMlThinkingPart[] = [];
  for (const raw of content) {
    if (!raw || typeof raw !== "object") continue;
    const part = raw as { type?: unknown; thinking?: unknown; redacted?: unknown };
    if (part.type !== "thinking") continue;
    if (typeof part.thinking !== "string" || !part.thinking.trim()) continue;
    parts.push({
      type: "thinking",
      content: markDataUris(part.thinking),
      ...(part.redacted ? { redacted: true as const } : {}),
    });
  }
  return parts;
}

export function toChatMlMessage(message: unknown): ChatMlMessage | undefined {
  if (!message || typeof message !== "object") return undefined;
  const msg = message as {
    role?: unknown;
    content?: unknown;
    toolCallId?: unknown;
    toolName?: unknown;
    isError?: unknown;
  };
  if (msg.role === "user") {
    return { role: "user", content: markDataUris(renderHistoryContent(msg.content)) };
  }
  if (msg.role === "assistant") {
    const content = markDataUris(extractText(msg.content));
    const thinking = extractThinking(msg.content);
    const toolCalls = historyToolCalls(msg.content);
    if (!content && !thinking.length && !toolCalls.length) return undefined;
    return {
      role: "assistant",
      ...(content ? { content } : {}),
      ...(thinking.length ? { thinking } : {}),
      ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
    };
  }
  if (msg.role === "toolResult") {
    return {
      role: "tool",
      tool_call_id: typeof msg.toolCallId === "string" ? msg.toolCallId : "",
      name: typeof msg.toolName === "string" ? msg.toolName : "",
      content: markDataUris(renderHistoryContent(msg.content)),
      ...(msg.isError ? { is_error: true as const } : {}),
    };
  }
  return undefined;
}

export function buildHistoryInput(messages: PiAgentMessages): ChatMlMessage[] | undefined {
  try {
    const history = convertToLlm(messages)
      .map((message) => toChatMlMessage(message))
      .filter((message): message is ChatMlMessage => message !== undefined);
    return history.length ? history : undefined;
  } catch {
    return undefined;
  }
}

export interface PiUsage {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  reasoning?: number;
  /** Subset of `cacheWrite`. Only Anthropic reports it. */
  cacheWrite1h?: number;
  cost?: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
}

/**
 * Whether the reasoning tokens can be split out of `output`.
 *
 * pi reports `reasoning` as a subset of `output`. A provider that reports more
 * reasoning than output would make the split produce a negative bucket, so both
 * {@link buildUsageDetails} and {@link buildCostDetails} fall back to a single
 * `output` bucket in that case. They MUST agree, otherwise a usage bucket ends
 * up without its cost counterpart.
 */
function resolveReasoningSplit(usage: PiUsage): { reasoning: number; canSplit: boolean } {
  const reasoning = usage.reasoning ?? 0;
  return { reasoning, canSplit: reasoning > 0 && reasoning <= usage.output };
}

/**
 * Changes the pi usage counts into Langfuse usage details. Langfuse counts each
 * token in one key only, but pi includes the reasoning tokens in `output`.
 */
export function buildUsageDetails(usage: PiUsage): Record<string, number> | undefined {
  const details: Record<string, number> = {};
  if (usage.input > 0) details.input = usage.input;
  const { reasoning, canSplit } = resolveReasoningSplit(usage);
  const output = canSplit ? usage.output - reasoning : usage.output;
  if (output > 0) details.output = output;
  if (canSplit) details.output_reasoning_tokens = reasoning;
  if (usage.cacheRead > 0) details.cache_read_input_tokens = usage.cacheRead;
  if (usage.cacheWrite > 0) details.cache_creation_input_tokens = usage.cacheWrite;
  return Object.keys(details).length ? details : undefined;
}

/**
 * Cost keys must mirror the usage keys ({@link buildUsageDetails}) — Langfuse
 * joins the two by name, and server-side pricing emits the same spellings. A
 * usage bucket without its cost twin makes the bucket's implied per-token rate
 * wrong in the UI even though the total stays correct.
 */
export function buildCostDetails(usage: PiUsage): Record<string, number> | undefined {
  const cost = usage.cost;
  if (!cost || !(cost.total > 0)) return undefined;
  const details: Record<string, number> = { total: cost.total };
  if (cost.input > 0) details.input = cost.input;
  if (cost.output > 0) {
    const { reasoning, canSplit } = resolveReasoningSplit(usage);
    if (canSplit) {
      const reasoningCost = cost.output * (reasoning / usage.output);
      const nonReasoningCost = cost.output - reasoningCost;
      if (nonReasoningCost > 0) details.output = nonReasoningCost;
      if (reasoningCost > 0) details.output_reasoning_tokens = reasoningCost;
    } else {
      details.output = cost.output;
    }
  }
  if (cost.cacheRead > 0) details.cache_read_input_tokens = cost.cacheRead;
  if (cost.cacheWrite > 0) details.cache_creation_input_tokens = cost.cacheWrite;
  return details;
}

// ---------------------------------------------------------------------------
// Runtime (isolated OTEL provider — never touches the global provider)
// ---------------------------------------------------------------------------

type TraceAttributes = Record<string, string | string[]>;

interface Runtime {
  processor: LangfuseSpanProcessor;
  provider: NodeTracerProvider;
  shutdown: boolean;
}

function isLangfuseSpan(span: { attributes: Record<string, unknown> }): boolean {
  const observationType = span.attributes["langfuse.observation.type"];
  return typeof observationType === "string";
}

function createRuntime(
  config: LangfuseConfig,
  resolveTraceAttributes: () => TraceAttributes,
): Runtime {
  const redactSecrets = createSecretRedactor(config.publicKey, config.secretKey);
  const processor = new LangfuseSpanProcessor({
    publicKey: config.publicKey,
    secretKey: config.secretKey,
    baseUrl: config.baseUrl,
    environment: config.environment,
    release: config.release,
    mediaUploadEnabled: config.mediaUploadEnabled,
    mask: ({ data }) => redactSecrets(data),
    shouldExportSpan: ({ otelSpan }) => isLangfuseSpan(otelSpan),
  });
  // Trace fields are stamped here rather than on the root span: Langfuse reads
  // them per span, and an extension must not install the global OTel context
  // manager that propagateAttributes() would need.
  const baseOnStart = processor.onStart.bind(processor);
  processor.onStart = (span, parentContext) => {
    baseOnStart(span, parentContext);
    span.setAttributes(resolveTraceAttributes());
  };
  const provider = new NodeTracerProvider({
    resource: defaultResource().merge(detectResources({ detectors: [envDetector] })),
    spanProcessors: [processor],
    sampler: new AlwaysOnSampler(),
    spanLimits: { attributeValueLengthLimit: Infinity, attributeCountLimit: Infinity },
  });
  setLangfuseTracerProvider(provider);
  return { processor, provider, shutdown: false };
}

// ---------------------------------------------------------------------------
// Per-prompt trace state
// ---------------------------------------------------------------------------

interface OpenGeneration {
  obs: LangfuseGeneration;
  index: number;
  sawFirstToken: boolean;
  finished: boolean;
}

interface PromptState {
  root: LangfuseSpan;
  turnNumber: number;
  generationCount: number;
  openGeneration?: OpenGeneration;
  openTools: Map<string, { obs: LangfuseTool; name: string; startedAt: Date }>;
  pendingToolResults: Array<{ tool_call_id: string; name: string; content: string }>;
  lastAssistantText?: string;
  sawError: boolean;
  userText: string;
  turnImages: PiImagePart[];
  systemPrompt?: string;
}

const DEBUG = process.env.PI_LANGFUSE_DEBUG === "true";
const debug = (...args: unknown[]) => {
  if (DEBUG) console.error("[pi-langfuse]", ...args);
};

export default function (pi: ExtensionAPI) {
  debug("factory start");
  const problems: string[] = [];
  const config = loadConfig(problems);
  if (!config) {
    pi.on("session_start", (_event, ctx) => {
      if (ctx.hasUI) {
        ctx.ui.setStatus("langfuse", `langfuse: off (${problems.join(", ") || "no keys"})`);
      }
    });
    return;
  }

  let runtime: Runtime | undefined;
  let state: PromptState | undefined;
  let traceAttributes: TraceAttributes = {};
  let gitBranch: string | undefined;
  let gitLocation: TraceNameFields = {};
  let sessionHadImages = false;
  let fallbackTurnCounter = 0;
  let lastPromptText = "";
  let lastContextHistory: ChatMlMessage[] | undefined;
  let compactionStartedAt: Date | undefined;
  const inheritedParent = readInheritedParent();
  const isAttached = inheritedParent?.source === "attached";
  const externalTrace = inheritedParent?.externalTrace ?? false;
  const inheritedParentEnv: Record<string, string | undefined> = {
    [ENV_TRACEPARENT]: process.env[ENV_TRACEPARENT],
    [ENV_PARENT_TRACE_ID]: process.env[ENV_PARENT_TRACE_ID],
    [ENV_PARENT_SPAN_ID]: process.env[ENV_PARENT_SPAN_ID],
    [ENV_PARENT_SESSION_ID]: process.env[ENV_PARENT_SESSION_ID],
    [ENV_PARENT_DEPTH]: process.env[ENV_PARENT_DEPTH],
    [ENV_PARENT_EXTERNAL_TRACE]: process.env[ENV_PARENT_EXTERNAL_TRACE],
  };

  const ensureRuntime = (): Runtime => {
    if (!runtime || runtime.shutdown) runtime = createRuntime(config, () => traceAttributes);
    return runtime;
  };

  const resolveTurnNumber = (ctx: ExtensionContext, promptText: string): number => {
    try {
      const entries = ctx.sessionManager.getEntries() as Array<{
        type?: string;
        message?: { role?: string; content?: unknown };
      }>;
      const userMessages = entries.filter(
        (e) => e.type === "message" && e.message?.role === "user",
      );
      let count = userMessages.length;
      const last = userMessages[userMessages.length - 1];
      // before_agent_start may fire before or after the prompt is appended.
      if (last && extractText(last.message?.content) !== promptText) count += 1;
      if (count < 1) count = 1;
      fallbackTurnCounter = count;
      return count;
    } catch {
      fallbackTurnCounter += 1;
      return fallbackTurnCounter;
    }
  };

  const closeDanglingObservations = (reason: "interrupted" | "superseded") => {
    if (!state) return;
    for (const [, tool] of state.openTools) {
      tool.obs.update({ level: "WARNING", statusMessage: `Tool run ${reason}`, metadata: { [reason]: true } });
      tool.obs.end();
    }
    state.openTools.clear();
    const gen = state.openGeneration;
    if (gen && !gen.finished) {
      gen.obs.update({ level: "WARNING", statusMessage: `Generation ${reason}`, metadata: { [reason]: true } });
      gen.obs.end();
      gen.finished = true;
    }
    state.openGeneration = undefined;
  };

  // The turn root is the parent for subagents. pi runs tool calls in parallel,
  // so one global variable cannot point to one of many tool spans.
  const publishParentContext = (root: LangfuseSpan, sessionId: string) => {
    const ctx = root.otelSpan.spanContext();
    // Do not publish a root that the sampler dropped. Child spans would point
    // to a trace with no exported root.
    if (!(ctx.traceFlags & TraceFlags.SAMPLED)) return;
    delete process.env[ENV_TRACEPARENT];
    process.env[ENV_PARENT_TRACE_ID] = ctx.traceId;
    process.env[ENV_PARENT_SPAN_ID] = ctx.spanId;
    process.env[ENV_PARENT_SESSION_ID] = sessionId;
    process.env[ENV_PARENT_DEPTH] = String((inheritedParent?.depth ?? 0) + 1);
    if (externalTrace) process.env[ENV_PARENT_EXTERNAL_TRACE] = "1";
    else delete process.env[ENV_PARENT_EXTERNAL_TRACE];
  };

  // A child must not attach to a turn that has ended. The inherited values
  // stay valid, so put them back instead of a plain delete.
  const withdrawParentContext = () => {
    for (const [key, value] of Object.entries(inheritedParentEnv)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };

  const finalizeRoot = (opts: { cancelled: boolean }) => {
    if (!state) return;
    closeDanglingObservations("interrupted");
    // A data: URI is only worth emitting if the processor swaps it for a media
    // reference; with uploads off it stays in the span as full base64.
    const media = config.mediaUploadEnabled ? state.turnImages : [];
    if (media.length) sessionHadImages = true;
    state.root.update({
      input: media.length ? { role: "user", content: toMultimodalContent(state.userText, media) } : undefined,
      output: state.lastAssistantText ? { role: "assistant", content: state.lastAssistantText } : undefined,
      level: state.sawError ? "ERROR" : undefined,
      metadata: {
        ...(state.turnImages.length ? { image_count: state.turnImages.length } : {}),
        ...(opts.cancelled ? { cancelled: true } : {}),
      },
    });
    state.root.end();
    withdrawParentContext();
    state = undefined;
  };

  // Flushing must never block pi's exit or the next prompt indefinitely.
  // The SDK's forceFlush awaits pending media uploads before the span export,
  // so a session that uploaded images gets a larger budget on the exit path —
  // process.exit would abort an in-flight upload and leave a media token
  // without its binary. Mid-session, timing out is harmless: the process
  // lives on and the upload finishes in the background.
  const FLUSH_TIMEOUT_MS = 3000;
  const EXIT_FLUSH_WITH_MEDIA_TIMEOUT_MS = 15000;
  const flush = async (budgetMs: number = FLUSH_TIMEOUT_MS) => {
    if (!runtime) return;
    try {
      let timer: NodeJS.Timeout | undefined;
      const raced = await Promise.race([
        runtime.processor.forceFlush().then(() => "done" as const),
        new Promise<"timeout">((resolve) => {
          timer = setTimeout(() => resolve("timeout"), budgetMs);
          timer.unref?.();
        }),
      ]);
      if (timer) clearTimeout(timer);
      if (raced === "timeout" && sessionHadImages) {
        console.error(
          `[pi-langfuse] flush timed out after ${budgetMs}ms with media pending — images may be missing from the trace`,
        );
      }
    } catch {
      // Tracing must never break the session.
    }
  };

  pi.on("session_start", async (_event, ctx) => {
    debug("session_start");
    if (ctx.hasUI) ctx.ui.setStatus("langfuse", "langfuse ✓");
    try {
      const result = await pi.exec("git", ["rev-parse", "--abbrev-ref", "HEAD"], { timeout: 1000 });
      gitBranch = result.code === 0 ? result.stdout.trim() : undefined;
    } catch {
      gitBranch = undefined;
    }
    if (config.traceName) {
      try {
        const result = await pi.exec("git", GIT_LOCATION_ARGS, { timeout: 1000 });
        gitLocation = result.code === 0 ? parseGitLocation(result.stdout) : {};
      } catch {
        gitLocation = {};
      }
    }
  });

  const traceName = (cwd: string): string => {
    if (!config.traceName) return TRACE_NAME;
    const project = basename(cwd);
    return renderTraceName(config.traceName, {
      project,
      repo: project,
      ...(gitBranch ? { branch: gitBranch } : {}),
      ...gitLocation,
    });
  };

  pi.on("before_agent_start", (event, ctx) => {
    debug("before_agent_start");
    ensureRuntime();
    debug("runtime ready"); 
    if (state) finalizeRoot({ cancelled: true });

    const sessionId = ctx.sessionManager.getSessionId();
    const turnNumber = resolveTurnNumber(ctx, event.prompt);
    const promptImages = extractImages(event.images);
    const userText = [event.prompt, ...promptImages.map(describeImage)].filter(Boolean).join("\n");
    lastPromptText = userText;
    lastContextHistory = undefined;
    const isSubagent = inheritedParent?.source === "subagent";
    traceAttributes = externalTrace
      ? {}
      : {
          ...(isSubagent ? {} : { [LangfuseOtelSpanAttributes.TRACE_NAME]: traceName(ctx.cwd) }),
          [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: isSubagent
            ? (inheritedParent!.sessionId ?? sessionId)
            : sessionId,
          [LangfuseOtelSpanAttributes.TRACE_TAGS]: BASE_TAGS,
          ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
        };

    const root = startObservation(
      isSubagent ? SUBAGENT_ROOT_OBSERVATION_NAME : ROOT_OBSERVATION_NAME,
      {
        input: { role: "user", content: userText },
        metadata: {
          source: "pi",
          extension: EXTENSION_NAME,
          extension_version: EXTENSION_VERSION,
          session_id: sessionId,
          turn_number: turnNumber,
          cwd: ctx.cwd,
          ...(gitBranch ? { git_branch: gitBranch } : {}),
          ...(ctx.model ? { model: ctx.model.id, provider: ctx.model.provider } : {}),
          ...(isSubagent
            ? { pi_subagent: true, subagent_depth: inheritedParent!.depth, parent_session_id: inheritedParent!.sessionId }
            : {}),
          ...(isAttached ? { attached_to_external_parent: true } : {}),
        },
      },
      { asType: "span", ...(inheritedParent ? { parentSpanContext: inheritedParent.spanContext } : {}) },
    );

    if (ctx.model?.id) root.otelSpan.setAttribute(LangfuseOtelSpanAttributes.OBSERVATION_MODEL, ctx.model.id);

    state = {
      root,
      turnNumber,
      generationCount: 0,
      openTools: new Map(),
      pendingToolResults: [],
      sawError: false,
      userText,
      turnImages: [...promptImages],
    };
    publishParentContext(root, sessionId);
    debug("root created, turn", turnNumber);
  });

  pi.on("context", (event) => {
    lastContextHistory = buildHistoryInput(event.messages);
    debug("context captured", lastContextHistory?.length ?? 0, "messages");
  });

  pi.on("agent_start", (_event, ctx) => {
    if (!state) return;
    const systemPrompt = readSystemPrompt(ctx);
    if (!systemPrompt) return;
    state.systemPrompt = systemPrompt;
    try {
      state.root.update({ metadata: { system_prompt: systemPrompt } });
    } catch {}
    debug("system prompt captured", systemPrompt.length);
  });

  pi.on("before_provider_request", (event, ctx) => {
    if (!state) return;
    if (state.openGeneration && !state.openGeneration.finished) {
      const gen = state.openGeneration;
      gen.obs.update({ level: "WARNING", statusMessage: "Superseded by provider retry", metadata: { superseded: true } });
      gen.obs.end();
    }
    const index = ++state.generationCount;
    const history = lastContextHistory;
    const baseInput: unknown[] =
      history ??
      (index === 1
        ? [{ role: "user", content: lastPromptText }]
        : state.pendingToolResults.length
          ? [{ role: "tool", tool_results: state.pendingToolResults }]
          : []);
    const generationInput = state.systemPrompt
      ? [{ role: "system", content: state.systemPrompt }, ...baseInput]
      : baseInput.length
        ? baseInput
        : undefined;

    const obs = state.root.startObservation(
      GENERATION_PREFIX,
      {
        input: attachToolDefinitions(generationInput, activeToolDefinitions(pi)),
        model: ctx.model?.id,
        modelParameters: extractModelParameters(event.payload, ctx.model, ctx.thinkingLevel),
        metadata: {
          assistant_index: index - 1,
          input_source: history ? "context" : "delta",
          ...(history ? { history_message_count: history.length } : {}),
          ...(ctx.model ? { provider: ctx.model.provider, context_window: ctx.model.contextWindow } : {}),
        },
      },
      { asType: "generation" },
    );
    state.openGeneration = { obs, index, sawFirstToken: false, finished: false };
  });

  pi.on("message_update", (event) => {
    const gen = state?.openGeneration;
    if (!gen || gen.finished || gen.sawFirstToken) return;
    const content = (event.message as { content?: unknown })?.content;
    if (
      extractText(content).length > 0 ||
      extractThinking(content).length > 0 ||
      extractToolCalls(content).length > 0
    ) {
      gen.sawFirstToken = true;
      gen.obs.update({ completionStartTime: new Date() });
    }
  });

  pi.on("message_end", (event) => {
    if (!state) return;
    const message = event.message as {
      role: string;
      content?: unknown;
      model?: string;
      responseModel?: string;
      provider?: string;
      api?: string;
      responseId?: string;
      stopReason?: string;
      errorMessage?: string;
      usage?: PiUsage;
    };
    if (message.role !== "assistant") return;
    const gen = state.openGeneration;
    if (!gen || gen.finished) return;

    const text = extractText(message.content);
    const tools = extractToolCalls(message.content);
    const thinking = extractThinking(message.content);
    const isError = message.stopReason === "error" || message.stopReason === "aborted";
    if (message.stopReason === "error") state.sawError = true;

    gen.obs.update({
      output: {
        role: "assistant",
        ...(text ? { content: text } : {}),
        ...(thinking.length ? { thinking } : {}),
        ...(tools.length ? { tool_calls: tools } : {}),
      },
      model: message.responseModel || message.model,
      usageDetails: message.usage ? buildUsageDetails(message.usage) : undefined,
      costDetails: message.usage ? buildCostDetails(message.usage) : undefined,
      ...(isError
        ? {
            level: "ERROR" as const,
            statusMessage: message.errorMessage || `stopReason: ${message.stopReason}`,
          }
        : {}),
      metadata: {
        tool_count: tools.length,
        ...(message.stopReason ? { stop_reason: message.stopReason } : {}),
        ...(message.responseId ? { response_id: message.responseId } : {}),
        ...(message.api ? { api: message.api } : {}),
        ...(message.responseModel && message.responseModel !== message.model
          ? { requested_model: message.model }
          : {}),
        ...(message.usage?.cacheWrite1h ? { cache_write_1h_tokens: message.usage.cacheWrite1h } : {}),
      },
    });
    gen.obs.end();
    gen.finished = true;
    state.openGeneration = undefined;
    if (text) state.lastAssistantText = text;
    state.pendingToolResults = [];
  });

  pi.on("tool_execution_start", (event) => {
    if (!state) return;
    const redactedArgs = redactLangfuseKeys(event.args) as Record<string, unknown>;
    const serializedArgs = safeStringify(redactedArgs);
    const hasDataUri = /data:[^;,]{0,100};base64,/.test(serializedArgs);
    let input: unknown = redactedArgs;
    if (hasDataUri) {
      input = serializedArgs.replace(
        /data:[^;,]{0,100};base64,[A-Za-z0-9+/]+=*/g,
        (uri) => `[data uri ~${Math.floor((uri.length * 3) / 4 / 1024)}KB]`,
      );
    }
    const obs = state.root.startObservation(
      `${TOOL_PREFIX} ${event.toolName}`,
      {
        input,
        metadata: {
          tool_name: event.toolName,
          tool_id: event.toolCallId,
        },
      },
      { asType: "tool" },
    );
    state.openTools.set(event.toolCallId, { obs, name: event.toolName, startedAt: new Date() });
  });

  pi.on("tool_execution_end", (event, ctx) => {
    if (!state) return;
    const open = state.openTools.get(event.toolCallId);
    if (!open) return;
    state.openTools.delete(event.toolCallId);

    const result = event.result as { content?: unknown; usage?: PiUsage } | undefined;
    const images = extractImages(result?.content);
    const rawOutput = renderContentWithImageMarkers(result?.content) || safeStringify(result?.content);
    if (event.isError) state.sawError = true;
    state.turnImages.push(...images);

    if (result?.usage) {
      const usageObs = startObservation(
        TOOL_USAGE_OBSERVATION_NAME,
        {
          usageDetails: buildUsageDetails(result.usage),
          costDetails: buildCostDetails(result.usage),
          // Best effort: pi does not record which model the tool used
          // internally. The session model keeps the no-cost fallback priceable;
          // the flag below marks the attribution as approximate.
          model: ctx.model?.id,
          metadata: {
            tool_call_id: event.toolCallId,
            tool_name: open.name,
            source: "tool_result_usage",
            model_is_session_model: true,
            ...(result.usage.cacheWrite1h ? { cache_write_1h_tokens: result.usage.cacheWrite1h } : {}),
          },
        },
        {
          asType: "generation",
          parentSpanContext: open.obs.otelSpan.spanContext(),
          startTime: open.startedAt,
        },
      );
      usageObs.end();
      debug("tool result usage traced", open.name, result.usage.input, result.usage.output);
    }

    open.obs.update({
      output: rawOutput || undefined,
      ...(event.isError ? { level: "ERROR" as const, statusMessage: "Tool execution failed" } : {}),
      metadata: {
        is_error: Boolean(event.isError),
        ...(images.length ? { image_count: images.length } : {}),
      },
    });
    open.obs.end();

    state.pendingToolResults.push({
      tool_call_id: event.toolCallId,
      name: open.name,
      content: rawOutput,
    });
  });

  const emitSummarizationGeneration = (
    name: string,
    ctx: ExtensionContext,
    attributes: {
      output?: { role: string; content: string };
      model?: string;
      usageDetails?: Record<string, number>;
      costDetails?: Record<string, number>;
      metadata: Record<string, unknown>;
    },
    startedAt?: Date,
  ): void => {
    if (state) {
      const obs = startObservation(name, attributes, {
        asType: "generation",
        parentSpanContext: state.root.otelSpan.spanContext(),
        ...(startedAt ? { startTime: startedAt } : {}),
      });
      obs.end();
      return;
    }
    // ensureRuntime is otherwise only called in before_agent_start; an idle
    // /compact in a fresh process would hit the unset tracer provider.
    ensureRuntime();
    const sessionId = ctx.sessionManager.getSessionId();
    traceAttributes = externalTrace
      ? {}
      : {
          ...(inheritedParent ? {} : { [LangfuseOtelSpanAttributes.TRACE_NAME]: `Pi ${name}` }),
          [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: inheritedParent?.sessionId ?? sessionId,
          [LangfuseOtelSpanAttributes.TRACE_TAGS]: BASE_TAGS,
          ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
        };
    const obs = startObservation(
      name,
      {
        ...attributes,
        metadata: {
          ...attributes.metadata,
          source: "pi",
          extension: EXTENSION_NAME,
          extension_version: EXTENSION_VERSION,
          session_id: sessionId,
        },
      },
      {
        asType: "generation",
        ...(startedAt ? { startTime: startedAt } : {}),
        ...(inheritedParent ? { parentSpanContext: inheritedParent.spanContext } : {}),
      },
    );
    obs.end();
    void flush();
  }

  pi.on("session_before_compact", () => {
    compactionStartedAt = new Date();
  });

  pi.on("session_compact", (event, ctx) => {
    const startedAt = compactionStartedAt;
    compactionStartedAt = undefined;
    const entry = event.compactionEntry as
      | { summary?: string; tokensBefore?: number; usage?: PiUsage; fromHook?: boolean }
      | undefined;
    const usage = entry?.usage;
    const summaryText = entry?.summary ?? "";
    emitSummarizationGeneration(
      COMPACTION_OBSERVATION_NAME,
      ctx,
      {
        output: summaryText ? { role: "assistant", content: summaryText } : undefined,
        model: ctx.model?.id,
        usageDetails: usage ? buildUsageDetails(usage) : undefined,
        costDetails: usage ? buildCostDetails(usage) : undefined,
        metadata: {
          compaction_reason: event.reason,
          will_retry: event.willRetry,
          from_extension: event.fromExtension,
          ...(usage?.cacheWrite1h ? { cache_write_1h_tokens: usage.cacheWrite1h } : {}),
          ...(entry?.fromHook ? { from_hook: true } : {}),
          ...(typeof entry?.tokensBefore === "number" ? { tokens_before: entry.tokensBefore } : {}),
          ...(ctx.model ? { provider: ctx.model.provider } : {}),
        },
      },
      startedAt,
    );
    debug("compaction traced", usage?.input, usage?.output, usage?.cost?.total);
  });

  // Branch summaries (session tree navigation) are the second slice of pi's
  // "Tools/summaries" bucket: a real summarization call whose usage lands on
  // the BranchSummaryEntry that session_tree exposes.
  pi.on("session_tree", (event, ctx) => {
    const entry = event.summaryEntry as
      | { summary?: string; usage?: PiUsage; fromHook?: boolean }
      | undefined;
    if (!entry) return; // plain navigation without a summarization call
    const usage = entry.usage;
    const summaryText = entry.summary ?? "";
    emitSummarizationGeneration(
      BRANCH_SUMMARY_OBSERVATION_NAME,
      ctx,
      {
        output: summaryText ? { role: "assistant", content: summaryText } : undefined,
        model: ctx.model?.id,
        usageDetails: usage ? buildUsageDetails(usage) : undefined,
        costDetails: usage ? buildCostDetails(usage) : undefined,
        metadata: {
          ...(event.fromExtension ? { from_extension: true } : {}),
          ...(entry.fromHook ? { from_hook: true } : {}),
          ...(usage?.cacheWrite1h ? { cache_write_1h_tokens: usage.cacheWrite1h } : {}),
          ...(ctx.model ? { provider: ctx.model.provider } : {}),
        },
      },
    );
    debug("branch summary traced", usage?.input, usage?.output, usage?.cost?.total);
  });

  pi.on("agent_settled", async (_event, ctx) => {
    if (!state) return;
    finalizeRoot({ cancelled: false });
    await flush();
    if (ctx.hasUI) ctx.ui.setStatus("langfuse", "langfuse ✓ (trace sent)");
  });

  pi.on("session_shutdown", async (event) => {
    if (state) finalizeRoot({ cancelled: true });
    const exitBudget = sessionHadImages ? EXIT_FLUSH_WITH_MEDIA_TIMEOUT_MS : FLUSH_TIMEOUT_MS;
    await flush(exitBudget);
    if (event.reason === "quit" && runtime && !runtime.shutdown) {
      runtime.shutdown = true;
      try {
        let timer: NodeJS.Timeout | undefined;
        await Promise.race([
          runtime.provider.shutdown(),
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, exitBudget);
            timer.unref?.();
          }),
        ]);
        if (timer) clearTimeout(timer);
      } catch {
        // ignore
      }
    }
  });
}

function safeStringify(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}
