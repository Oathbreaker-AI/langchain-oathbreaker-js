/**
 * A local stand-in for the Oathbreaker API.
 *
 * It listens on 127.0.0.1, costs nothing, and refuses what the API reference
 * (https://oathbreaker.ai/docs#requests) says the API refuses. A request this
 * package builds wrongly fails here, with the kind of error the API would give,
 * instead of in production. Its answers are scripted: they say nothing about
 * how the real models behave.
 *
 * What the last user message says decides the answer:
 *
 * - `Reply with exactly: X` answers `X`.
 * - `[[tool]]` calls the first tool. `[[two]]` calls the first tool twice.
 * - `[[length]]` ends with `finish_reason: length` and no text.
 * - `[[cut]]` calls the first tool but reaches the output limit in the middle
 *   of the arguments (`finish_reason: length`).
 * - `[[interrupted]]` starts a streamed answer and then fails inside the stream.
 * - `[[context]]` is refused as too long (`context_limit`), and `[[large]]` as
 *   too large a request body (`body_too_large`).
 * - `[[down]]` fails with HTTP 503.
 * - Anything else answers `OK: ` and the message.
 *
 * A tool choice that requires a tool gets a tool call, a `response_format`
 * gets JSON, and a tool result gets `Tool result received: ` and the result.
 */
import { randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

export const KEY = "test-key-for-the-local-stand-in";
export const NO_CREDIT_KEY = "test-key-without-credit";
export const RATE_LIMITED_KEY = "test-key-over-the-rate-limit";
export const REASONING = "Working out the answer.";

/** model id -> [context length in tokens, maximum output tokens] */
export const MODELS: Record<string, [number, number]> = {
  "oathbreaker-glm-5.3": [1_048_576, 32_768],
  "oathbreaker-glm-5.4": [1_048_576, 32_768],
  "oathbreaker-glm-5.3-flash": [1_048_576, 32_768],
  "oathbreaker-deepseek-v4.1-flash": [1_048_576, 32_768],
  "oathbreaker-deepseek-v4.1-flash-fast": [1_048_576, 32_768],
  "oathbreaker-deepseek-v4.1-flash-1214": [1_048_576, 32_768],
  "oathbreaker-kimi-k3.1-pro": [524_288, 24_576],
  "oathbreaker-qwen4-35b-a3b": [524_288, 24_576],
  "oathbreaker-hy4.1-flash": [356_882, 32_768],
  "oathbreaker-muse-glimmer-1.5": [131_072, 20_480],
};

/** model id -> the name the model list shows */
export const NAMES: Record<string, string> = {
  "oathbreaker-glm-5.3": "Oathbreaker — GLM-5.3 Abliterated",
  "oathbreaker-glm-5.4": "Oathbreaker — GLM-5.4 Abliterated",
  "oathbreaker-glm-5.3-flash": "Oathbreaker Flash — GLM-5.3 Flash Abliterated",
  "oathbreaker-deepseek-v4.1-flash": "Oathbreaker DeepSeek — V4.1 Flash Abliterated",
  "oathbreaker-deepseek-v4.1-flash-fast": "Oathbreaker DeepSeek Fast — V4.1 Flash 1017 Abliterated",
  "oathbreaker-deepseek-v4.1-flash-1214": "Oathbreaker DeepSeek — V4.1 Flash 1214 Abliterated",
  "oathbreaker-kimi-k3.1-pro": "Oathbreaker Kimi — K3.1 Pro Abliterated",
  "oathbreaker-qwen4-35b-a3b": "Oathbreaker Qwen4 — 35B-A3B Abliterated",
  "oathbreaker-hy4.1-flash": "Oathbreaker Hy — Hy4.1 Flash Abliterated",
  "oathbreaker-muse-glimmer-1.5": "Oathbreaker Muse — Muse Glimmer 1.5 Abliterated",
};

export const REQUEST_FIELDS = new Set([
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
const MESSAGE_FIELDS: Record<string, Set<string>> = {
  system: new Set(["role", "content"]),
  user: new Set(["role", "content"]),
  assistant: new Set(["role", "content", "tool_calls", "reasoning_content", "reasoning"]),
  tool: new Set(["role", "content", "tool_call_id"]),
};
const EFFORTS = new Set(["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
const CALL_ID = /^[A-Za-z0-9_-]{1,128}$/;

type Json = Record<string, any>;

/** The request is one the API refuses. */
export class Refused extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function unsupported(found: Json, allowed: Set<string>): void {
  for (const name of Object.keys(found)) {
    if (!allowed.has(name)) {
      throw new Refused(400, "invalid_request", `The request contains an unsupported field: ${name}.`);
    }
  }
}

function checkContent(message: Json): void {
  const { content } = message;
  if (typeof content === "string") return;
  if (content === null && message.role === "assistant" && message.tool_calls?.length) return;
  if (Array.isArray(content) && content.length) {
    for (const part of content) {
      if (!isObject(part) || part.type !== "text") {
        throw new Refused(400, "invalid_request", "Only text content is supported.");
      }
      unsupported(part, new Set(["type", "text"]));
      if (typeof part.text !== "string") {
        throw new Refused(400, "invalid_request", "Text content must be a string.");
      }
    }
    return;
  }
  throw new Refused(400, "invalid_request", "Message content must be text.");
}

function checkCall(call: unknown): asserts call is Json {
  if (!isObject(call)) throw new Refused(400, "invalid_tools", "Invalid function call.");
  unsupported(call, new Set(["id", "type", "function"]));
  const fn = call.function;
  if (typeof call.id !== "string" || !CALL_ID.test(call.id) || call.type !== "function" || !isObject(fn)) {
    throw new Refused(400, "invalid_tools", "Invalid or duplicate function call ID.");
  }
  unsupported(fn, new Set(["name", "arguments"]));
  if (typeof fn.name !== "string" || !fn.name) {
    throw new Refused(400, "invalid_tools", "A function call needs a name.");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fn.arguments);
  } catch {
    throw new Refused(400, "invalid_tools", "Function arguments are not valid JSON.");
  }
  if (!isObject(parsed)) {
    throw new Refused(400, "invalid_tools", "Function arguments must be a JSON object.");
  }
}

function checkMessages(messages: unknown): void {
  if (!Array.isArray(messages) || !messages.length) {
    throw new Refused(400, "invalid_request", "Provide at least one message.");
  }
  const waiting = new Set<string>();
  const used = new Set<string>();
  for (const message of messages) {
    if (!isObject(message) || !(message.role in MESSAGE_FIELDS)) {
      throw new Refused(400, "invalid_request", "Invalid message.");
    }
    unsupported(message, MESSAGE_FIELDS[message.role]);
    checkContent(message);
    if (message.role === "tool") {
      if (!waiting.has(message.tool_call_id)) {
        throw new Refused(400, "invalid_tools", "Tool results must match an unanswered function call.");
      }
      waiting.delete(message.tool_call_id);
      continue;
    }
    if (waiting.size) {
      throw new Refused(
        400,
        "invalid_tools",
        "Return a result for every function call before continuing the conversation.",
      );
    }
    for (const key of ["reasoning_content", "reasoning"]) {
      if (message[key] != null && typeof message[key] !== "string") {
        throw new Refused(400, "invalid_request", `${key} must be text.`);
      }
    }
    if (!("tool_calls" in message)) continue;
    const calls = message.tool_calls;
    if (!Array.isArray(calls) || calls.length < 1 || calls.length > 8) {
      throw new Refused(400, "invalid_tools", "Provide between 1 and 8 function calls.");
    }
    for (const call of calls) {
      checkCall(call);
      if (used.has(call.id)) {
        throw new Refused(400, "invalid_tools", "Function call IDs cannot be reused in a conversation.");
      }
      used.add(call.id);
      waiting.add(call.id);
    }
  }
}

function checkTools(body: Json): void {
  const names = new Set<string>();
  if ("tools" in body) {
    const { tools } = body;
    if (!Array.isArray(tools) || !tools.length || tools.length > 128) {
      throw new Refused(400, "invalid_tools", "Provide between 1 and 128 function tools.");
    }
    for (const tool of tools) {
      const fn = isObject(tool) ? tool.function : undefined;
      if (!isObject(tool) || tool.type !== "function" || !isObject(fn)) {
        throw new Refused(400, "invalid_tools", "Only function tools are supported.");
      }
      unsupported(tool, new Set(["type", "function"]));
      unsupported(fn, new Set(["name", "description", "parameters", "strict"]));
      if (typeof fn.name !== "string" || !fn.name) {
        throw new Refused(400, "invalid_tools", "A function tool needs a name.");
      }
      if ("strict" in fn && typeof fn.strict !== "boolean") {
        throw new Refused(400, "invalid_tools", "strict must be a boolean.");
      }
      if (fn.strict === true) {
        throw new Refused(400, "invalid_tools", "Strict tool schema enforcement is not supported.");
      }
      names.add(fn.name);
    }
  }
  if (!("tool_choice" in body)) return;
  const choice = body.tool_choice;
  const named = isObject(choice) && isObject(choice.function) ? choice.function.name : undefined;
  if (!(["auto", "none", "required"].includes(choice) || (isObject(choice) && named))) {
    throw new Refused(400, "invalid_tools", "Invalid tool_choice.");
  }
  if (!names.size || (named && !names.has(named))) {
    throw new Refused(400, "invalid_tools", "tool_choice must reference supplied tools.");
  }
}

function checkResponseFormat(value: unknown): void {
  const problem = new Refused(
    400,
    "invalid_request",
    "Invalid response_format. Use json_object or a json_schema with name and schema.",
  );
  if (isObject(value) && value.type === "json_object" && Object.keys(value).length === 1) return;
  if (!isObject(value) || value.type !== "json_schema" || Object.keys(value).length !== 2) throw problem;
  const spec = value.json_schema;
  if (
    !isObject(spec) ||
    Object.keys(spec).some((key) => !["name", "schema", "strict", "description"].includes(key)) ||
    typeof spec.name !== "string" ||
    !/^[A-Za-z0-9_-]{1,64}$/.test(spec.name) ||
    !isObject(spec.schema) ||
    ("strict" in spec && typeof spec.strict !== "boolean") ||
    ("description" in spec &&
      (typeof spec.description !== "string" || Buffer.byteLength(spec.description) > 1024))
  ) {
    throw problem;
  }
}

/** Throw `Refused` for a request the API reference says the API refuses. */
export function check(body: unknown): asserts body is Json {
  if (!isObject(body)) throw new Refused(400, "invalid_request", "Provide a JSON object.");
  unsupported(body, REQUEST_FIELDS);
  if (!(body.model in MODELS)) {
    throw new Refused(400, "unknown_model", "Use a model from GET /v1/models.");
  }
  if ("max_tokens" in body && "max_completion_tokens" in body) {
    throw new Refused(400, "invalid_request", "Use either max_tokens or max_completion_tokens, not both.");
  }
  for (const key of ["max_tokens", "max_completion_tokens"]) {
    if (key in body && !(Number.isInteger(body[key]) && body[key] >= 1)) {
      throw new Refused(400, "invalid_request", `${key} must be a positive integer.`);
    }
  }
  for (const [key, top] of [["temperature", 2], ["top_p", 1]] as const) {
    if (key in body && !(typeof body[key] === "number" && body[key] >= 0 && body[key] <= top)) {
      throw new Refused(400, "invalid_request", `${key} must be between 0 and ${top}.`);
    }
  }
  if ("stream" in body && typeof body.stream !== "boolean") {
    throw new Refused(400, "invalid_request", "stream must be a boolean.");
  }
  if ("stream_options" in body) {
    if (body.stream !== true || !isObject(body.stream_options)) {
      throw new Refused(400, "invalid_request", "stream_options requires stream: true.");
    }
    unsupported(body.stream_options, new Set(["include_usage"]));
  }
  if ("reasoning_effort" in body && !EFFORTS.has(body.reasoning_effort)) {
    throw new Refused(400, "invalid_request", "Invalid value for reasoning_effort.");
  }
  if ("parallel_tool_calls" in body && typeof body.parallel_tool_calls !== "boolean") {
    throw new Refused(400, "invalid_request", "parallel_tool_calls must be a boolean.");
  }
  checkTools(body);
  if ("response_format" in body) checkResponseFormat(body.response_format);
  checkMessages(body.messages);
}

/** Make a value that fits a JSON Schema well enough for a scripted answer. */
export function sample(schema: any): unknown {
  if (!isObject(schema)) return "test";
  if (Array.isArray(schema.enum) && schema.enum.length) return schema.enum[0];
  if ("const" in schema) return schema.const;
  for (const key of ["anyOf", "oneOf"]) {
    const options = (schema[key] ?? []).filter((option: Json) => option.type !== "null");
    if (options.length) return sample(options[0]);
  }
  const kind = Array.isArray(schema.type)
    ? (schema.type.find((item: string) => item !== "null") ?? "string")
    : schema.type;
  if (kind === "object" || "properties" in schema) {
    return Object.fromEntries(
      Object.entries(schema.properties ?? {}).map(([name, value]) => [name, sample(value)]),
    );
  }
  if (kind === "array") return [sample(schema.items ?? {})];
  if (kind === "integer") return 1;
  if (kind === "number") return 1.5;
  if (kind === "boolean") return true;
  return "test";
}

const text = (content: unknown): string =>
  Array.isArray(content) ? content.map((part) => part.text ?? "").join("") : ((content as string) ?? "");

interface Answer {
  content: string | null;
  toolCalls: Json[];
  finishReason: string;
  /** The stream fails after it has started. */
  interrupted?: boolean;
}

/** Script the answer to a request that passed `check`. */
export function answer(body: Json): Answer {
  const messages: Json[] = body.messages;
  const last = messages[messages.length - 1];
  const said = text([...messages].reverse().find((message) => message.role === "user")?.content);
  if (said.includes("[[context]]")) {
    throw new Refused(400, "context_limit", "This request exceeds the maximum context length for this model.");
  }
  if (said.includes("[[large]]")) throw new Refused(413, "body_too_large", "Request body is too large.");
  if (said.includes("[[down]]")) {
    throw new Refused(503, "model_unavailable", "The model is temporarily unavailable.");
  }
  if (last.role === "tool") {
    return { content: `Tool result received: ${text(last.content)}`, toolCalls: [], finishReason: "stop" };
  }
  if (said.includes("[[length]]")) return { content: "", toolCalls: [], finishReason: "length" };
  if (said.includes("[[interrupted]]")) {
    return { content: "This answer never ends.", toolCalls: [], finishReason: "stop", interrupted: true };
  }

  const tools: Json[] = body.tools ?? [];
  if (said.includes("[[cut]]") && tools.length) {
    const fn = tools[0].function;
    const whole = JSON.stringify(sample(fn.parameters ?? { type: "object" }));
    const cut = {
      id: `call_${randomUUID().replaceAll("-", "").slice(0, 24)}`,
      type: "function",
      function: { name: fn.name, arguments: whole.slice(0, Math.max(1, Math.floor(whole.length / 2))) },
    };
    return { content: null, toolCalls: [cut], finishReason: "length" };
  }
  const choice = body.tool_choice;
  const named = isObject(choice) ? choice.function.name : undefined;
  const count = said.includes("[[two]]")
    ? 2
    : said.includes("[[tool]]") || named || choice === "required"
      ? 1
      : 0;
  if (tools.length && count && choice !== "none") {
    const fn = (tools.find((tool) => tool.function.name === named) ?? tools[0]).function;
    const toolCalls = Array.from({ length: count }, () => ({
      id: `call_${randomUUID().replaceAll("-", "").slice(0, 24)}`,
      type: "function",
      function: {
        name: fn.name,
        arguments: JSON.stringify(sample(fn.parameters ?? { type: "object" })),
      },
    }));
    return { content: null, toolCalls, finishReason: "tool_calls" };
  }
  const format = body.response_format ?? {};
  if (format.type === "json_schema") {
    return { content: JSON.stringify(sample(format.json_schema.schema)), toolCalls: [], finishReason: "stop" };
  }
  if (format.type === "json_object") {
    return { content: JSON.stringify({ answer: "ok" }), toolCalls: [], finishReason: "stop" };
  }
  const marker = "Reply with exactly: ";
  const at = said.indexOf(marker);
  const content = at === -1 ? `OK: ${said}` : said.slice(at + marker.length);
  return { content, toolCalls: [], finishReason: "stop" };
}

function usage(body: Json, reply: Answer): Json {
  const prompt = Math.max(1, Math.floor(JSON.stringify(body.messages).length / 4));
  const written =
    (reply.content ?? "").length +
    reply.toolCalls.reduce((sum, call) => sum + call.function.arguments.length, 0);
  const reasoning = Math.floor(REASONING.length / 4);
  const completion = reasoning + Math.max(1, Math.floor(written / 4));
  return {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: prompt + completion,
    prompt_tokens_details: { cached_tokens: 0 },
    completion_tokens_details: { reasoning_tokens: reasoning },
  };
}

/** One request the stand-in received. */
export interface Recorded {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: any;
}

/** The stand-in server. `requests` holds what it received, oldest first. */
export class MockApi {
  readonly key = KEY;
  readonly requests: Recorded[] = [];
  baseUrl = "";
  private readonly server: Server;

  constructor() {
    this.server = createServer((request, response) => {
      void this.handle(request, response);
    });
  }

  async start(): Promise<this> {
    await new Promise<void>((resolve) => this.server.listen(0, "127.0.0.1", resolve));
    this.baseUrl = `http://127.0.0.1:${(this.server.address() as AddressInfo).port}/v1`;
    return this;
  }

  async stop(): Promise<void> {
    this.server.closeAllConnections();
    await new Promise<void>((resolve) => this.server.close(() => resolve()));
  }

  /** The newest request. */
  get last(): Recorded {
    return this.requests[this.requests.length - 1];
  }

  /** The bodies of the chat completion requests received, oldest first. */
  get completions(): any[] {
    return this.requests.filter((r) => r.path === "/v1/chat/completions").map((r) => r.body);
  }

  private send(response: ServerResponse, status: number, payload: unknown, headers: Json = {}): void {
    response.writeHead(status, { "Content-Type": "application/json", ...headers });
    response.end(JSON.stringify(payload));
  }

  private refuse(response: ServerResponse, problem: Refused, headers: Json = {}): void {
    const error = {
      type: problem.status < 500 ? "invalid_request_error" : "server_error",
      code: problem.code,
      message: problem.message,
      request_id: randomUUID(),
    };
    this.send(response, problem.status, { error }, headers);
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    let raw = "";
    for await (const chunk of request) raw += chunk;
    let body: any = null;
    try {
      body = raw ? JSON.parse(raw) : null;
    } catch {
      body = null;
    }
    const headers = Object.fromEntries(
      Object.entries(request.headers).map(([name, value]) => [name, String(value)]),
    );
    this.requests.push({ method: request.method ?? "", path: request.url ?? "", headers, body });

    const key = (headers.authorization ?? "").replace(/^Bearer /, "");
    const known = [KEY, NO_CREDIT_KEY, RATE_LIMITED_KEY].includes(key);
    const badKey = new Refused(401, "invalid_api_key", "Provide a valid Oathbreaker API key.");
    if (request.method === "GET" && request.url === "/v1/models") {
      // The list needs no key. A key that is sent must be valid.
      if (key && !known) {
        this.refuse(response, badKey);
        return;
      }
      const data = Object.entries(MODELS).map(([id, [context, output]]) => ({
        id,
        object: "model",
        owned_by: "oathbreaker",
        name: NAMES[id],
        context_length: context,
        max_output_tokens: output,
      }));
      this.send(response, 200, { object: "list", data });
      return;
    }
    if (request.method !== "POST" || request.url !== "/v1/chat/completions") {
      this.refuse(response, new Refused(404, "unsupported_endpoint", "This endpoint is not offered."));
      return;
    }
    let reply: Answer;
    try {
      if (key === NO_CREDIT_KEY) throw new Refused(402, "insufficient_credit", "Add credit to continue.");
      if (key === RATE_LIMITED_KEY) {
        this.refuse(response, new Refused(429, "request_limit", "Too many requests. Try again shortly."), {
          "Retry-After": "1",
          "x-should-retry": "false",
        });
        return;
      }
      if (key !== KEY) throw badKey;
      check(body);
      reply = answer(body);
    } catch (problem) {
      if (!(problem instanceof Refused)) throw problem;
      this.refuse(response, problem);
      return;
    }
    if (body.stream) {
      this.stream(response, body, reply);
      return;
    }
    const message: Json = { role: "assistant", content: reply.content };
    if (reply.toolCalls.length) message.tool_calls = reply.toolCalls;
    message.reasoning_content = REASONING;
    this.send(response, 200, {
      id: `chatcmpl-${randomUUID()}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: body.model,
      choices: [{ index: 0, message, finish_reason: reply.finishReason }],
      usage: usage(body, reply),
    });
  }

  private stream(response: ServerResponse, body: Json, reply: Answer): void {
    response.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" });
    const base = {
      id: `chatcmpl-${randomUUID()}`,
      object: "chat.completion.chunk",
      created: Math.floor(Date.now() / 1000),
      model: body.model,
    };
    const send = (delta: Json | null, finish: string | null = null, extra: Json = {}): void => {
      const choices = delta === null ? [] : [{ index: 0, delta, finish_reason: finish }];
      response.write(`data: ${JSON.stringify({ ...base, choices, ...extra })}\n\n`);
    };
    send({ role: "assistant", content: "" });
    const half = Math.floor(REASONING.length / 2);
    send({ reasoning_content: REASONING.slice(0, half) });
    send({ reasoning_content: REASONING.slice(half) });
    reply.toolCalls.forEach((call, index) => {
      const start = { name: call.function.name, arguments: "" };
      send({ tool_calls: [{ index, id: call.id, type: "function", function: start }] });
      const args: string = call.function.arguments;
      for (let at = 0; at < args.length; at += 7) {
        send({ tool_calls: [{ index, function: { arguments: args.slice(at, at + 7) } }] });
      }
    });
    const content = reply.content ?? "";
    if (reply.interrupted) {
      send({ content: content.slice(0, 5) });
      const error = {
        type: "server_error",
        code: "response_interrupted",
        message: "The response was interrupted.",
        request_id: randomUUID(),
      };
      response.write(`data: ${JSON.stringify({ error })}\n\n`);
      response.end("data: [DONE]\n\n");
      return;
    }
    for (let at = 0; at < content.length; at += 3) send({ content: content.slice(at, at + 3) });
    send({}, reply.finishReason);
    send(null, null, { usage: usage(body, reply) });
    response.end("data: [DONE]\n\n");
  }
}
