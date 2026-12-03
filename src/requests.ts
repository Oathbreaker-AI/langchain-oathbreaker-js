/**
 * Shape a Chat Completions request into the form Oathbreaker's API accepts.
 *
 * The API takes a fixed set of request fields and refuses a request that
 * carries any other one, or one that is `null` (HTTP 400), before any credit is
 * reserved. The list is published at https://oathbreaker.ai/docs#requests.
 * LangChain, and the code built on it, adds fields that OpenAI accepts and
 * Oathbreaker does not list, such as a `name` on a message, `stop`, `seed` or
 * `user`, so every request goes through `shapeRequest` before it is sent.
 */
import { stopList } from "./stop.js";

/** Every top-level field POST /v1/chat/completions accepts. */
export const ALLOWED_FIELDS: ReadonlySet<string> = new Set([
  "model",
  "messages",
  "max_tokens",
  "max_completion_tokens",
  "temperature",
  "top_p",
  "stream",
  "stream_options",
  "reasoning_effort",
  "response_format",
  "tools",
  "tool_choice",
  "parallel_tool_calls",
]);

// Bookkeeping fields. Leaving them out cannot change an answer, so they are
// left out without a warning.
const BOOKKEEPING: ReadonlySet<string> = new Set([
  "user",
  "metadata",
  "store",
  "service_tier",
  "prompt_cache_key",
  "prompt_cache_retention",
  "prompt_cache_options",
  "safety_identifier",
]);

const NAME = /^[A-Za-z0-9_-]{1,64}$/;
const TOOL_CALL_ID = /^[A-Za-z0-9_-]{1,128}$/;
const ROLES: Record<string, string> = {
  system: "system",
  developer: "system",
  user: "user",
  assistant: "assistant",
  tool: "tool",
};
const DESCRIPTION_BYTES = 1024;

type Json = Record<string, any>;

/** The request asks for something Oathbreaker's API does not offer. */
export class UnsupportedByOathbreaker extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnsupportedByOathbreaker";
  }
}

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** Join a message's text parts into one string. The models read text only. */
function textOf(content: unknown, role: string): string | null {
  if (content == null || typeof content === "string") return content ?? null;
  if (!Array.isArray(content)) return String(content);
  const parts: string[] = [];
  for (const part of content) {
    if (typeof part === "string") parts.push(part);
    else if (isObject(part) && part.type === "text") parts.push(String(part.text ?? ""));
    else if (role === "tool") {
      // A tool may return structured data. Send it as the JSON it is.
      return JSON.stringify(content);
    } else {
      const kind = isObject(part) ? part.type : typeof part;
      throw new UnsupportedByOathbreaker(
        `Oathbreaker models read text only, and this ${role} message has a "${kind}" part. ` +
          "Take images, audio and files out of the message.",
      );
    }
  }
  return parts.join("");
}

/**
 * Return tool call arguments as the JSON object string the API requires.
 *
 * An answer cut off at the output limit can leave half-written arguments in
 * the history. The API refuses those, which would block every later request in
 * the conversation, so they are sent as an empty object.
 */
function argumentsOf(raw: unknown): string {
  if (isObject(raw)) return JSON.stringify(raw);
  if (typeof raw === "string") {
    try {
      if (isObject(JSON.parse(raw))) return raw;
    } catch {
      // Not JSON. Fall through.
    }
  }
  return "{}";
}

/**
 * Rewrite tool call ids the API would refuse.
 *
 * The API takes ids of 1 to 128 letters, digits, `_` and `-`, and each id may
 * be used once in a conversation. A history that came from another provider
 * can break both rules, so an id is rewritten the same way on the assistant
 * message that makes the call and on the tool message that answers it.
 */
class CallIds {
  private readonly used = new Set<string>();
  private readonly waiting = new Map<string, string[]>();

  call(original: unknown): string {
    const text = typeof original === "string" ? original : "";
    const clean = text.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 128) || "call";
    let candidate = clean;
    for (let attempt = 2; this.used.has(candidate); attempt += 1) {
      const suffix = `_${attempt}`;
      candidate = clean.slice(0, 128 - suffix.length) + suffix;
    }
    this.used.add(candidate);
    this.waiting.set(text, [...(this.waiting.get(text) ?? []), candidate]);
    return candidate;
  }

  result(original: unknown): string {
    const text = typeof original === "string" ? original : "";
    const next = this.waiting.get(text)?.shift();
    if (next) return next;
    if (TOOL_CALL_ID.test(text)) return text;
    return text.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 128) || "call";
  }
}

/**
 * Rebuild each message with only the fields the API takes.
 *
 * `reasoning` holds the reasoning text of earlier answers by the id of the
 * first tool call they made. LangChain leaves it out of the messages it writes.
 */
export function shapeMessages(messages: unknown[], reasoning?: ReadonlyMap<string, string>): Json[] {
  const ids = new CallIds();
  return messages.map((source) => {
    const given = isObject(source) ? source.role : undefined;
    if (!isObject(source) || given === "function" || source.function_call != null) {
      throw new UnsupportedByOathbreaker(
        "Oathbreaker supports tool calling with `tools`, not the older `functions` format. " +
          "Use `bindTools` and tool messages.",
      );
    }
    const role = ROLES[String(given)];
    if (!role) {
      throw new UnsupportedByOathbreaker(
        `Oathbreaker accepts system, user, assistant and tool messages. Got a message with the role "${given}".`,
      );
    }
    const content = textOf(source.content, role);
    const message: Json = { role, content: content || "" };
    if (role === "assistant") {
      const calls = source.tool_calls;
      if (Array.isArray(calls) && calls.length) {
        const thought =
          reasoning?.get(String(calls[0]?.id)) ?? source.reasoning_content ?? source.reasoning;
        message.content = content || null;
        message.tool_calls = calls.map((call) => ({
          id: ids.call(call?.id),
          type: "function",
          function: {
            name: call?.function?.name,
            arguments: argumentsOf(call?.function?.arguments),
          },
        }));
        if (typeof thought === "string" && thought) {
          // The API asks for the reasoning behind a tool call to be sent back
          // with it. Reasoning behind a plain answer is not sent again: it
          // would be charged as input on every turn.
          message.reasoning_content = thought;
        }
      }
    } else if (role === "tool") {
      message.tool_call_id = ids.result(source.tool_call_id);
    }
    return message;
  });
}

/** Return the tools as plain function definitions, and the names sent without strict. */
function shapeTools(tools: unknown[]): { tools: Json[]; notStrict: string[] } {
  const notStrict: string[] = [];
  const shaped = tools.map((tool) => {
    const fn = isObject(tool) ? tool.function : undefined;
    if (!isObject(tool) || tool.type !== "function" || !isObject(fn)) {
      const kind = isObject(tool) ? tool.type : typeof tool;
      throw new UnsupportedByOathbreaker(
        `Oathbreaker supports function tools only, and got a tool of type "${kind}". ` +
          "Hosted tools such as web search are not offered.",
      );
    }
    const definition: Json = {};
    for (const key of ["name", "description", "parameters"]) {
      if (fn[key] != null) definition[key] = fn[key];
    }
    if (fn.strict === true) notStrict.push(String(fn.name));
    else if (fn.strict === false) definition.strict = false;
    return { type: "function", function: definition };
  });
  return { tools: shaped, notStrict };
}

/** Shorten `text` to at most `limit` bytes of UTF-8. */
function fit(text: string, limit: number): string {
  const encoder = new TextEncoder();
  if (encoder.encode(text).length <= limit) return text;
  let kept = "";
  let size = 0;
  for (const character of text) {
    size += encoder.encode(character).length;
    if (size > limit) break;
    kept += character;
  }
  return kept;
}

/** Keep the parts of a `response_format` the API takes. */
function shapeResponseFormat(value: unknown): Json {
  if (isObject(value) && value.type === "json_object") return { type: "json_object" };
  const spec = isObject(value) ? value.json_schema : undefined;
  if (!isObject(value) || value.type !== "json_schema" || !isObject(spec) || !isObject(spec.schema)) {
    throw new UnsupportedByOathbreaker(
      'Oathbreaker takes `response_format` as {"type": "json_object"} or ' +
        '{"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}.',
    );
  }
  let name = String(spec.name || "response");
  if (!NAME.test(name)) name = name.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 64) || "response";
  const shaped: Json = { name, schema: spec.schema };
  if (typeof spec.description === "string" && spec.description) {
    shaped.description = fit(spec.description, DESCRIPTION_BYTES);
  }
  if (typeof spec.strict === "boolean") shaped.strict = spec.strict;
  return { type: "json_schema", json_schema: shaped };
}

export interface Shaped {
  /** The request to send. */
  request: Json;
  /** The stop sequences taken out of it. The caller applies them to the answer. */
  stops: string[];
}

/**
 * Return the request with only what Oathbreaker's API accepts.
 *
 * Throws `UnsupportedByOathbreaker` when a setting would change the shape of
 * the answer (`n` above 1, `logprobs`, the `functions` format), or the request
 * uses a message or tool type the API has none of.
 */
export function shapeRequest(
  request: Json,
  warn: (message: string) => void,
  reasoning?: ReadonlyMap<string, string>,
): Shaped {
  const stops = stopList(request.stop);
  const shaped: Json = {};
  const leftOut: string[] = [];
  for (const [key, value] of Object.entries(request)) {
    // The API refuses a field that is null. Leaving it out says the same.
    if (value == null || key === "messages" || key === "stop") continue;
    if (ALLOWED_FIELDS.has(key)) shaped[key] = value;
    else if (BOOKKEEPING.has(key)) continue;
    else if (key === "n") {
      if (value !== 1) {
        throw new UnsupportedByOathbreaker("Oathbreaker returns one answer per request, so `n` must be 1.");
      }
    } else if (key === "logprobs" || key === "top_logprobs") {
      if (value) {
        throw new UnsupportedByOathbreaker(
          `Oathbreaker does not return log probabilities. Remove \`${key}\`.`,
        );
      }
    } else if (key === "functions" || key === "function_call") {
      throw new UnsupportedByOathbreaker(
        "Oathbreaker supports tool calling with `tools`, not the older `functions` format. " +
          `Use \`bindTools\` instead of \`${key}\`.`,
      );
    } else leftOut.push(key);
  }

  if (leftOut.length) {
    const names = leftOut
      .sort()
      .map((name) => `\`${name}\``)
      .join(", ");
    warn(
      `Oathbreaker's API does not take ${names}, so it was left out of the request. ` +
        "The fields it takes are listed at https://oathbreaker.ai/docs#requests",
    );
  }

  if ("max_tokens" in shaped && "max_completion_tokens" in shaped) {
    // The API takes one output budget. With two, the smaller keeps both promises.
    shaped.max_tokens = Math.min(shaped.max_tokens, shaped.max_completion_tokens);
    delete shaped.max_completion_tokens;
  }

  if (Array.isArray(shaped.tools) && shaped.tools.length) {
    const { tools, notStrict } = shapeTools(shaped.tools);
    shaped.tools = tools;
    if (notStrict.length && !("response_format" in shaped)) {
      const names = notStrict.map((name) => `\`${name}\``).join(", ");
      warn(
        `Oathbreaker does not enforce strict tool schemas, so ${names} was sent without \`strict\`. ` +
          "Check tool arguments in your own code.",
      );
    }
  } else {
    // Nothing to call, so nothing to choose between.
    for (const key of ["tools", "tool_choice", "parallel_tool_calls"]) delete shaped[key];
  }
  if (shaped.tool_choice === "any") shaped.tool_choice = "required";

  // The API takes `stream_options` only with `stream: true`.
  if (!shaped.stream) delete shaped.stream_options;

  if ("response_format" in shaped) shaped.response_format = shapeResponseFormat(shaped.response_format);

  shaped.messages = shapeMessages(Array.isArray(request.messages) ? request.messages : [], reasoning);
  return { request: shaped, stops };
}
