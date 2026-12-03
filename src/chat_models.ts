import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { ContextOverflowError } from "@langchain/core/errors";
import type { BaseLanguageModelInput, StructuredOutputMethodOptions } from "@langchain/core/language_models/base";
import type { ModelProfile } from "@langchain/core/language_models/profile";
import { AIMessage, type BaseMessage, type BaseMessageChunk } from "@langchain/core/messages";
import type { ChatGenerationChunk, ChatResult } from "@langchain/core/outputs";
import type { Runnable } from "@langchain/core/runnables";
import { getEnvironmentVariable } from "@langchain/core/utils/env";
import type { SerializableSchema } from "@langchain/core/utils/standard_schema";
import type { InteropZodType } from "@langchain/core/utils/types";
import {
  type ChatOpenAICallOptions,
  ChatOpenAICompletions,
  type ChatOpenAIFields,
  normalizeHeaders,
  OpenAIClient,
  wrapOpenAIClientError,
} from "@langchain/openai";

import { API_BASE, modelProfile } from "./models.js";
import { shapeRequest } from "./requests.js";
import { cut, StreamCutter } from "./stop.js";
import { VERSION } from "./version.js";

/** How much the model reasons. The API also takes OpenAI's other values and rounds them down. */
export type OathbreakerReasoningEffort = "low" | "high" | "max" | "none" | "minimal" | "medium" | "xhigh";

export interface ChatOathbreakerCallOptions extends Omit<ChatOpenAICallOptions, "reasoningEffort"> {
  /** How much the model reasons on this call: `"low"`, `"high"` or `"max"`. */
  reasoningEffort?: OathbreakerReasoningEffort;
}

export interface ChatOathbreakerInput extends Omit<ChatOpenAIFields, "apiKey" | "model"> {
  /** The model to use, such as `oathbreaker-glm-5.3`. */
  model?: string;
  /** Oathbreaker API key. Read from `OATHBREAKER_API_KEY` if not passed. */
  apiKey?: string;
  /** How much the model reasons: `"low"`, `"high"` or `"max"`. */
  reasoningEffort?: OathbreakerReasoningEffort;
  /**
   * Called when a request is changed so that the API accepts it. By default
   * each distinct message is printed once with `console.warn`.
   */
  onWarning?: (message: string) => void;
}

type OutputSchema<RunOutput extends Record<string, any>> =
  | InteropZodType<RunOutput>
  | SerializableSchema<RunOutput>
  | Record<string, any>;

const STOP_WARNING =
  "Oathbreaker's API has no stop sequences, so the answer is cut at yours after it arrives. " +
  "The model still writes its whole answer and the account pays for all of it; `maxTokens` limits that.";

const warned = new Set<string>();

function warnOnce(message: string): void {
  if (warned.has(message)) return;
  warned.add(message);
  console.warn(`[langchain-oathbreaker] ${message}`);
}

/**
 * Headers for the HTTP client, with nothing from an OpenAI setup in them.
 *
 * The OpenAI SDK adds an organization, a project and any `OPENAI_CUSTOM_HEADERS`
 * it finds in the environment to every request it sends, whatever the address.
 * Those belong to an OpenAI account, so they are held back from Oathbreaker.
 */
function clientHeaders(apiKey: string, custom: unknown): Record<string, any> {
  const headers: Record<string, string | null> = {
    "OpenAI-Organization": null,
    "OpenAI-Project": null,
  };
  for (const line of (getEnvironmentVariable("OPENAI_CUSTOM_HEADERS") ?? "").split("\n")) {
    const colon = line.indexOf(":");
    const name = colon === -1 ? "" : line.slice(0, colon).trim();
    if (!name) continue;
    // Left alone, an Authorization header here would replace the Oathbreaker
    // key on every request.
    headers[name] = name.toLowerCase() === "authorization" ? `Bearer ${apiKey}` : null;
  }
  // The Python package has the same name; the note in brackets tells them apart.
  headers["User-Agent"] = `langchain-oathbreaker/${VERSION} (js)`;
  return { ...headers, ...normalizeHeaders(custom as Parameters<typeof normalizeHeaders>[0]) };
}

/** Return the reasoning text an earlier answer came with, if it kept any. */
function reasoningOf(message: AIMessage): string | undefined {
  const kept = message.additional_kwargs?.reasoning_content;
  if (typeof kept === "string" && kept) return kept;
  if (!Array.isArray(message.content)) return undefined;
  const parts = message.content
    .filter((block: any) => block?.type === "reasoning" && typeof block.reasoning === "string")
    .map((block: any) => block.reasoning as string);
  return parts.length ? parts.join("") : undefined;
}

/** Tell LangChain when a refused request was too long for the model. */
function wrapError(error: any): unknown {
  if (error?.code === "context_limit" || error?.code === "body_too_large") {
    return ContextOverflowError.fromError(error);
  }
  return wrapOpenAIClientError(error);
}

/**
 * The answer reached its output limit in the middle of a tool call.
 *
 * The API reference says never to run an incomplete tool call. LangChain fills
 * in the missing end of a streamed call's arguments and would hand the call to
 * an agent as if it were whole, so this class throws instead.
 */
export class IncompleteToolCallError extends Error {
  constructor() {
    super(
      "The answer reached its output limit in the middle of a tool call, so the call is incomplete and " +
        "was not passed on. Raise `maxTokens`, or lower `reasoningEffort`: reasoning counts towards the same limit.",
    );
    this.name = "IncompleteToolCallError";
  }
}

/** Whether a tool call's arguments are a complete JSON object. */
function isWhole(args: unknown): boolean {
  if (typeof args !== "string") return false;
  try {
    const parsed: unknown = JSON.parse(args);
    return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed);
  } catch {
    return false;
  }
}

/** Throw when a finished answer holds a tool call that the output limit cut short. */
function checkCompletion(completion: any): any {
  for (const choice of completion?.choices ?? []) {
    if (choice.finish_reason !== "length") continue;
    for (const call of choice.message?.tool_calls ?? []) {
      if (!isWhole(call?.function?.arguments)) throw new IncompleteToolCallError();
    }
  }
  return completion;
}

/** Pass a streamed answer on, and throw at its end if the output limit cut a tool call short. */
async function* checkStream(stream: AsyncIterable<any>): AsyncGenerator<any> {
  const written = new Map<number, string>();
  let finish: unknown;
  for await (const chunk of stream) {
    for (const choice of chunk.choices ?? []) {
      for (const piece of choice.delta?.tool_calls ?? []) {
        const index = piece.index ?? 0;
        written.set(index, (written.get(index) ?? "") + (piece.function?.arguments ?? ""));
      }
      if (choice.finish_reason) finish = choice.finish_reason;
    }
    yield chunk;
  }
  if (finish === "length" && ![...written.values()].every(isWhole)) throw new IncompleteToolCallError();
}

/** Cut a finished answer at the first stop sequence. */
function cutCompletion(completion: any, stops: string[]): any {
  for (const choice of completion?.choices ?? []) {
    const message = choice.message;
    if (typeof message?.content !== "string") continue;
    const { text, found } = cut(message.content, stops);
    if (!found) continue;
    message.content = text;
    // Had the model stopped there, it would not have gone on to call tools.
    delete message.tool_calls;
    choice.finish_reason = "stop";
  }
  return completion;
}

/** Cut a streamed answer at the first stop sequence. */
async function* cutStream(stream: AsyncIterable<any>, stops: string[]): AsyncGenerator<any> {
  // The stream is read to its end even after the cut. Closing it early would
  // cancel a request that is still charged as usual.
  const cutter = new StreamCutter(stops);
  let last: any;
  for await (const chunk of stream) {
    for (const choice of chunk.choices ?? []) {
      const delta = choice.delta;
      if (!delta) continue;
      if (cutter.found) {
        // The answer is already cut. What still matters is how the request
        // ended and what it cost.
        delta.content = "";
        delete delta.tool_calls;
        delete delta.reasoning_content;
        delete delta.reasoning;
      } else {
        let text = cutter.feed(delta.content ?? "");
        // Text held back in case it began a stop sequence did not.
        if (choice.finish_reason && !cutter.found) text += cutter.flush();
        if (text || delta.content != null) delta.content = text;
      }
      if (cutter.found && choice.finish_reason) choice.finish_reason = "stop";
    }
    if (chunk.choices?.length) last = chunk;
    yield chunk;
  }
  const held = cutter.found ? "" : cutter.flush();
  if (held && last) {
    const { usage: _usage, ...rest } = last;
    yield { ...rest, choices: [{ index: 0, delta: { content: held }, finish_reason: null }] };
  }
}

/**
 * Chat models served by [Oathbreaker AI](https://oathbreaker.ai).
 *
 * Oathbreaker is a prepaid API with an OpenAI-style Chat Completions endpoint.
 * This class sends each request in the form that endpoint accepts.
 *
 * Setup: install `langchain-oathbreaker` and `@langchain/core`, and set
 * `OATHBREAKER_API_KEY`. Create a key at https://oathbreaker.ai/dashboard.
 *
 * @example
 * ```typescript
 * import { ChatOathbreaker } from "langchain-oathbreaker";
 *
 * const model = new ChatOathbreaker({ model: "oathbreaker-glm-5.3", maxTokens: 2048 });
 * const message = await model.invoke("Reply with exactly: Oathbreaker connected.");
 * console.log(message.content);
 * ```
 */
export class ChatOathbreaker extends ChatOpenAICompletions<ChatOathbreakerCallOptions> {
  static lc_name(): string {
    return "ChatOathbreaker";
  }

  _llmType(): string {
    return "oathbreaker";
  }

  get lc_secrets(): { [key: string]: string } | undefined {
    return { apiKey: "OATHBREAKER_API_KEY" };
  }

  lc_serializable = true;

  lc_namespace = ["langchain", "chat_models", "oathbreaker"];

  /** How much the model reasons: `"low"`, `"high"` or `"max"`. */
  reasoningEffort?: OathbreakerReasoningEffort;

  private readonly warn: (message: string) => void;

  // The reasoning text of earlier answers, by the id of the first tool call
  // they made. It is set by the methods that start a request and taken by
  // `completionWithRetry` before anything is awaited in between.
  private pendingReasoning?: Map<string, string>;

  constructor(model: string, fields?: Omit<ChatOathbreakerInput, "model">);
  constructor(fields?: ChatOathbreakerInput);
  constructor(modelOrFields?: string | ChatOathbreakerInput, fieldsArg?: Omit<ChatOathbreakerInput, "model">) {
    const fields: ChatOathbreakerInput =
      typeof modelOrFields === "string" ? { ...(fieldsArg ?? {}), model: modelOrFields } : (modelOrFields ?? {});
    const apiKey = fields.apiKey || getEnvironmentVariable("OATHBREAKER_API_KEY");
    if (!apiKey) {
      throw new Error(
        "No Oathbreaker API key. Set OATHBREAKER_API_KEY or pass `apiKey`. " +
          "Create a key at https://oathbreaker.ai/dashboard",
      );
    }
    if (!fields.model) {
      throw new Error('ChatOathbreaker needs a `model`, such as "oathbreaker-glm-5.3".');
    }
    const baseURL = fields.configuration?.baseURL || getEnvironmentVariable("OATHBREAKER_BASE_URL") || API_BASE;
    super({
      // A timeout does not show that nothing was charged, so a failed request
      // is not repeated unless you ask for it.
      maxRetries: 0,
      // Milliseconds. A generation can run for up to ten minutes.
      timeout: 650_000,
      ...fields,
      apiKey,
      configuration: { ...fields.configuration, baseURL },
    } as ChatOpenAIFields);

    // The base class fills these from the OPENAI_* environment variables.
    // Nothing from an OpenAI account may reach Oathbreaker.
    this.apiKey = apiKey;
    this.organization = undefined;
    this.clientConfig = {
      ...this.clientConfig,
      apiKey,
      baseURL,
      organization: null,
      project: null,
      defaultHeaders: clientHeaders(apiKey, fields.configuration?.defaultHeaders),
    };
    this.reasoningEffort = fields.reasoningEffort ?? (fields.reasoning?.effort as OathbreakerReasoningEffort);
    this.warn = fields.onWarning ?? warnOnce;
    this._addVersion("langchain-oathbreaker", VERSION);
  }

  protected get streamEventProvider(): string {
    return "oathbreaker";
  }

  get profile(): ModelProfile {
    return modelProfile(this.model);
  }

  getLsParams(options: this["ParsedCallOptions"]): ReturnType<ChatOpenAICompletions["getLsParams"]> {
    return { ...super.getLsParams(options), ls_provider: "oathbreaker" };
  }

  _getClientOptions(
    options: Parameters<ChatOpenAICompletions["_getClientOptions"]>[0],
  ): ReturnType<ChatOpenAICompletions["_getClientOptions"]> {
    if (!this.client) {
      // The base class would put its own name in front of the User-Agent.
      this.client = new OpenAIClient({ ...this.clientConfig, timeout: this.timeout, maxRetries: 0 });
    }
    return { ...this.clientConfig, ...options };
  }

  invocationParams(
    options?: this["ParsedCallOptions"],
    extra?: { streaming?: boolean },
  ): ReturnType<ChatOpenAICompletions["invocationParams"]> {
    const params = super.invocationParams(options, extra);
    // The base class sends a reasoning effort for OpenAI's reasoning models only.
    const effort =
      options?.reasoningEffort ?? options?.reasoning?.effort ?? this.reasoningEffort ?? this.reasoning?.effort;
    if (effort && params.reasoning_effort == null) {
      (params as Record<string, unknown>).reasoning_effort = effort;
    }
    return params;
  }

  private remember(messages: BaseMessage[]): void {
    const reasoning = new Map<string, string>();
    for (const message of messages) {
      if (!AIMessage.isInstance(message) || !message.tool_calls?.length) continue;
      const text = reasoningOf(message);
      const id = message.tool_calls[0].id;
      if (text && id) reasoning.set(id, text);
    }
    this.pendingReasoning = reasoning.size ? reasoning : undefined;
  }

  async _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    this.remember(messages);
    return super._generate(messages, options, runManager);
  }

  async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    this.remember(messages);
    yield* super._streamResponseChunks(messages, options, runManager);
  }

  async *_streamChatModelEvents(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): ReturnType<ChatOpenAICompletions["_streamChatModelEvents"]> {
    this.remember(messages);
    yield* super._streamChatModelEvents(messages, options, runManager);
  }

  // The base class hands a `json_schema` response format to the OpenAI SDK's
  // parser, which only accepts strict tools. Oathbreaker does not offer those,
  // so every request goes through `create` and LangChain parses the answer.
  async completionWithRetry(request: any, requestOptions?: any): Promise<any> {
    const reasoning = this.pendingReasoning;
    this.pendingReasoning = undefined;
    const { request: shaped, stops } = shapeRequest(request, this.warn, reasoning);
    const { maxRetries, ...sdkOptions } = requestOptions ?? {};
    const clientOptions = this._getClientOptions(sdkOptions);
    const result = await this.caller.callWithOptions({ maxRetries }, async () => {
      try {
        return await this.client.chat.completions.create(shaped as any, clientOptions);
      } catch (error) {
        throw wrapError(error);
      }
    });
    if (stops.length) this.warn(STOP_WARNING);
    if (shaped.stream) {
      const stream = result as unknown as AsyncIterable<any>;
      return checkStream(stops.length ? cutStream(stream, stops) : stream);
    }
    return checkCompletion(stops.length ? cutCompletion(result, stops) : result);
  }

  protected _convertCompletionsDeltaToBaseMessageChunk(
    delta: Record<string, any>,
    rawResponse: OpenAIClient.ChatCompletionChunk,
    defaultRole?: OpenAIClient.Chat.ChatCompletionRole,
  ): BaseMessageChunk {
    const chunk = super._convertCompletionsDeltaToBaseMessageChunk(delta, rawResponse, defaultRole);
    chunk.response_metadata = { ...chunk.response_metadata, model_provider: "oathbreaker" };
    return chunk;
  }

  protected _convertCompletionsMessageToBaseMessage(
    message: OpenAIClient.ChatCompletionMessage,
    rawResponse: OpenAIClient.ChatCompletion,
  ): BaseMessage {
    const converted = super._convertCompletionsMessageToBaseMessage(message, rawResponse);
    converted.response_metadata = { ...converted.response_metadata, model_provider: "oathbreaker" };
    return converted;
  }

  /**
   * Return a model whose answers follow `outputSchema`.
   *
   * By default the schema is bound as a tool the model must call
   * (`method: "functionCalling"`). `"jsonSchema"` sends it as `response_format`
   * and `"jsonMode"` asks for a JSON object; with those two the API passes the
   * request on to the model and does not check the answer.
   */
  withStructuredOutput<RunOutput extends Record<string, any> = Record<string, any>>(
    outputSchema: OutputSchema<RunOutput>,
    config?: StructuredOutputMethodOptions<false>,
  ): Runnable<BaseLanguageModelInput, RunOutput>;

  withStructuredOutput<RunOutput extends Record<string, any> = Record<string, any>>(
    outputSchema: OutputSchema<RunOutput>,
    config?: StructuredOutputMethodOptions<true>,
  ): Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }>;

  withStructuredOutput<RunOutput extends Record<string, any> = Record<string, any>>(
    outputSchema: OutputSchema<RunOutput>,
    config?: StructuredOutputMethodOptions<boolean>,
  ):
    | Runnable<BaseLanguageModelInput, RunOutput>
    | Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }>;

  withStructuredOutput<RunOutput extends Record<string, any> = Record<string, any>>(
    outputSchema: OutputSchema<RunOutput>,
    config?: StructuredOutputMethodOptions<boolean>,
  ):
    | Runnable<BaseLanguageModelInput, RunOutput>
    | Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }> {
    const ensured = { ...config };
    if (ensured.method === undefined) ensured.method = "functionCalling";
    return super.withStructuredOutput<RunOutput>(outputSchema, ensured);
  }
}
