// `ChatOathbreaker` against a local stand-in for the API.
//
// The stand-in refuses what the API reference says the API refuses, so these
// tests fail if a request carries anything the API does not take.
import assert from "node:assert/strict";
import { test } from "node:test";

import { ContextOverflowError } from "@langchain/core/errors";
import { AIMessage, type AIMessageChunk, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { createAgent, providerStrategy } from "langchain";
import { z } from "zod";

import { ChatOathbreaker, IncompleteToolCallError, UnsupportedByOathbreaker, VERSION } from "../src/index.js";
import { chat, cleanEnvironment, MODEL, withApi } from "./helpers.js";
import { NO_CREDIT_KEY, RATE_LIMITED_KEY, REASONING } from "./mock-api.js";

const getWeather = tool(async ({ city }: { city: string }) => `Sunny in ${city}.`, {
  name: "get_weather",
  description: "Get the weather in a city.",
  schema: z.object({ city: z.string() }),
});

const Joke = z
  .object({
    setup: z.string().describe("The setup of the joke"),
    punchline: z.string().describe("The punchline of the joke"),
  })
  .describe("A joke to tell the user.");

const JOKE = { setup: "test", punchline: "test" };

async function collect(stream: AsyncIterable<AIMessageChunk>): Promise<{ whole: AIMessageChunk; chunks: AIMessageChunk[] }> {
  const chunks: AIMessageChunk[] = [];
  for await (const chunk of stream) chunks.push(chunk);
  return { whole: chunks.slice(1).reduce((sum, chunk) => sum.concat(chunk), chunks[0]), chunks };
}

// Setting up

test("the key and address come from Oathbreaker variables", () =>
  withApi(async (api) => {
    process.env.OATHBREAKER_API_KEY = api.key;
    process.env.OATHBREAKER_BASE_URL = api.baseUrl;
    const message = await new ChatOathbreaker(MODEL).invoke("Reply with exactly: ready");
    assert.equal(message.content, "ready");
  }));

test("defaults", () => {
  cleanEnvironment();
  const model = new ChatOathbreaker({ model: "oathbreaker-kimi-k3.1-pro", apiKey: "k" });
  assert.equal(model.clientConfig.baseURL, "https://oathbreaker.ai/v1");
  assert.equal(model.timeout, 650_000);
  assert.equal(model._llmType(), "oathbreaker");
  assert.equal(model.getLsParams({} as never).ls_provider, "oathbreaker");
  assert.equal(model.profile.maxInputTokens, 524_288);
  assert.equal(model.profile.maxOutputTokens, 24_576);
  assert.equal(model.profile.toolCalling, true);
  assert.equal(model.profile.imageInputs, false);
  assert.deepEqual(new ChatOathbreaker({ model: "a-model-added-later", apiKey: "k" }).profile, {});
  const glm54 = new ChatOathbreaker({ model: "oathbreaker-glm-5.4", apiKey: "k" });
  assert.equal(glm54.profile.maxInputTokens, 1_048_576);
  assert.equal(glm54.profile.maxOutputTokens, 32_768);
  const hy41 = new ChatOathbreaker({ model: "oathbreaker-hy4.1-flash", apiKey: "k" });
  assert.equal(hy41.profile.maxInputTokens, 356_882);
  assert.equal(hy41.profile.maxOutputTokens, 32_768);
  const glimmer = new ChatOathbreaker({ model: "oathbreaker-muse-glimmer-1.5", apiKey: "k" });
  assert.equal(glimmer.profile.maxInputTokens, 131_072);
  assert.equal(glimmer.profile.maxOutputTokens, 20_480);
  const qwen4 = new ChatOathbreaker({ model: "oathbreaker-qwen4-35b-a3b", apiKey: "k" });
  assert.equal(qwen4.profile.maxInputTokens, 524_288);
  assert.equal(qwen4.profile.maxOutputTokens, 24_576);
  for (const deepseek of ["oathbreaker-deepseek-v4.1-flash", "oathbreaker-deepseek-v4.1-flash-1214"]) {
    const profile = new ChatOathbreaker({ model: deepseek, apiKey: "k" }).profile;
    assert.equal(profile.maxInputTokens, 1_048_576);
    assert.equal(profile.maxOutputTokens, 32_768);
  }
});

test("a missing key or model is an error, even with an OpenAI key set", () => {
  cleanEnvironment();
  process.env.OPENAI_API_KEY = "sk-openai-key";
  assert.throws(() => new ChatOathbreaker({ model: MODEL }), /OATHBREAKER_API_KEY/);
  assert.throws(() => new ChatOathbreaker({ apiKey: "k" }), /needs a `model`/);
  cleanEnvironment();
});

for (const authorization of ["Authorization", "authorization", "AUTHORIZATION"]) {
  test(`nothing from an OpenAI setup reaches Oathbreaker (${authorization})`, () =>
    withApi(async (api) => {
      process.env.OPENAI_API_KEY = "sk-openai-key";
      process.env.OPENAI_ADMIN_KEY = "sk-admin-key";
      process.env.OPENAI_BASE_URL = "http://127.0.0.1:9/v1";
      process.env.OPENAI_API_BASE = "http://127.0.0.1:9/v1";
      process.env.OPENAI_ORG_ID = "org-secret";
      process.env.OPENAI_ORGANIZATION = "org-secret";
      process.env.OPENAI_PROJECT_ID = "proj-secret";
      process.env.OPENAI_CUSTOM_HEADERS = `${authorization}: Bearer sk-ambient\nX-Corp-Token: corp-secret`;
      const model = chat(api);
      assert.equal((await model.invoke("Reply with exactly: ok")).content, "ok");
      await collect(await model.stream("Reply with exactly: ok"));
      assert.equal(api.requests.length, 2);
      for (const request of api.requests) {
        assert.equal(request.headers.authorization, `Bearer ${api.key}`);
        const sent = JSON.stringify(request.headers);
        for (const secret of ["sk-openai", "sk-admin", "sk-ambient", "org-secret", "proj-secret", "corp-"]) {
          assert.equal(sent.includes(secret), false, secret);
        }
        assert.equal("openai-organization" in request.headers, false);
        assert.equal("openai-project" in request.headers, false);
        assert.equal("x-corp-token" in request.headers, false);
      }
    }));
}

test("requests name this package, and your own headers are sent", () =>
  withApi(async (api) => {
    await chat(api).invoke("hi");
    assert.equal(api.last.headers["user-agent"], `langchain-oathbreaker/${VERSION} (js)`);
    assert.equal(api.last.path, "/v1/chat/completions");
    const headers = { "User-Agent": "my-app/1.0", "X-Mine": "yes" };
    await chat(api, { configuration: { defaultHeaders: headers } }).invoke("hi");
    assert.equal(api.last.headers["user-agent"], "my-app/1.0");
    assert.equal(api.last.headers["x-mine"], "yes");
  }));

// One answer

test("invoke", () =>
  withApi(async (api) => {
    const warnings: string[] = [];
    const message = await chat(api, {}, warnings).invoke("Reply with exactly: Oathbreaker connected.");
    assert.deepEqual(api.last.body, {
      model: MODEL,
      stream: false,
      messages: [{ role: "user", content: "Reply with exactly: Oathbreaker connected." }],
    });
    assert.equal(message.content, "Oathbreaker connected.");
    assert.equal(message.additional_kwargs.reasoning_content, REASONING);
    assert.equal(message.response_metadata.model_provider, "oathbreaker");
    assert.equal(message.response_metadata.model_name, MODEL);
    assert.equal(message.response_metadata.finish_reason, "stop");
    assert.equal(message.usage_metadata!.input_tokens + message.usage_metadata!.output_tokens, message.usage_metadata!.total_tokens);
    assert.ok(message.usage_metadata!.output_token_details!.reasoning! > 0);
    assert.deepEqual(warnings, []);
  }));

test("settings are sent under the names the API takes", () =>
  withApi(async (api) => {
    const model = chat(api, { maxTokens: 2048, temperature: 0.3, topP: 0.8, reasoningEffort: "max" });
    await model.invoke([new SystemMessage("Be brief."), new HumanMessage("hi")]);
    assert.deepEqual(api.last.body, {
      model: MODEL,
      stream: false,
      max_tokens: 2048,
      temperature: 0.3,
      top_p: 0.8,
      reasoning_effort: "max",
      messages: [
        { role: "system", content: "Be brief." },
        { role: "user", content: "hi" },
      ],
    });
  }));

test("the reasoning effort can be set in three ways", () =>
  withApi(async (api) => {
    await chat(api, { reasoning: { effort: "high" } }).invoke("hi");
    assert.equal(api.last.body.reasoning_effort, "high");
    await chat(api, { reasoningEffort: "low" }).invoke("hi", { reasoningEffort: "max" });
    assert.equal(api.last.body.reasoning_effort, "max");
    await chat(api, { modelKwargs: { reasoning_effort: "high" } }).invoke("hi");
    assert.equal(api.last.body.reasoning_effort, "high");
  }));

test("an answer cut off by the output budget says so", () =>
  withApi(async (api) => {
    const message = await chat(api).invoke("[[length]]");
    assert.equal(message.content, "");
    assert.equal(message.response_metadata.finish_reason, "length");
  }));

test("names on messages do not break the request", () =>
  withApi(async (api) => {
    const message = await chat(api).invoke([new HumanMessage({ content: "Reply with exactly: hi Ada", name: "ada" })]);
    assert.equal(message.content, "hi Ada");
    assert.deepEqual(api.last.body.messages, [{ role: "user", content: "Reply with exactly: hi Ada" }]);
  }));

test("images are refused before anything is sent", () =>
  withApi(async (api) => {
    const picture = new HumanMessage({
      content: [
        { type: "text", text: "What is this?" },
        { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
      ],
    });
    await assert.rejects(chat(api).invoke([picture]), UnsupportedByOathbreaker);
    assert.equal(api.requests.length, 0);
  }));

test("batch", () =>
  withApi(async (api) => {
    const answers = await chat(api).batch(["Reply with exactly: a", "Reply with exactly: b"]);
    assert.deepEqual(answers.map((answer) => answer.content), ["a", "b"]);
  }));

// Streaming

test("stream", () =>
  withApi(async (api) => {
    const { whole, chunks } = await collect(await chat(api).stream("Reply with exactly: one two three four"));
    assert.ok(chunks.length > 3);
    assert.equal(whole.content, "one two three four");
    assert.equal(whole.additional_kwargs.reasoning_content, REASONING);
    assert.equal(whole.response_metadata.model_provider, "oathbreaker");
    assert.equal(whole.response_metadata.finish_reason, "stop");
    assert.ok(whole.usage_metadata!.total_tokens > 0);
    assert.equal(api.last.body.stream, true);
    assert.deepEqual(api.last.body.stream_options, { include_usage: true });
  }));

test("streaming set on the model", () =>
  withApi(async (api) => {
    assert.equal((await chat(api, { streaming: true }).invoke("Reply with exactly: streamed")).content, "streamed");
    assert.equal(api.last.body.stream, true);
  }));

// Tools

test("a tool conversation", () =>
  withApi(async (api) => {
    const model = chat(api).bindTools([getWeather]);
    const question = new HumanMessage("[[tool]] What is the weather in Lisbon?");
    const asked = await model.invoke([question]);
    assert.equal(asked.content, "");
    assert.deepEqual(asked.tool_calls!.map((made) => [made.name, made.args]), [["get_weather", { city: "test" }]]);
    assert.equal(api.last.body.tools[0].function.name, "get_weather");
    assert.equal("strict" in api.last.body.tools[0].function, false);

    const result = await getWeather.invoke(asked.tool_calls![0]);
    const answer = await model.invoke([question, asked, result]);
    assert.equal(answer.content, "Tool result received: Sunny in test.");
    const sent = api.last.body.messages;
    assert.deepEqual(sent[1], {
      role: "assistant",
      content: null,
      tool_calls: [
        { id: asked.tool_calls![0].id, type: "function", function: { name: "get_weather", arguments: '{"city":"test"}' } },
      ],
      reasoning_content: REASONING,
    });
    assert.deepEqual(sent[2], { role: "tool", content: "Sunny in test.", tool_call_id: asked.tool_calls![0].id });
  }));

test("a streamed tool call is put together", () =>
  withApi(async (api) => {
    const model = chat(api).bindTools([getWeather]);
    const { whole } = await collect(await model.stream("[[two]] weather in two places"));
    assert.deepEqual(whole.tool_calls!.map((made) => [made.name, made.args]), [
      ["get_weather", { city: "test" }],
      ["get_weather", { city: "test" }],
    ]);
    assert.equal(new Set(whole.tool_calls!.map((made) => made.id)).size, 2);
    assert.equal(whole.response_metadata.finish_reason, "tool_calls");
  }));

test("a tool call cut off at the output limit is an error", () =>
  withApi(async (api) => {
    // The API reference says never to run an incomplete tool call. Left alone,
    // LangChain fills in the end of a streamed call's arguments and hands the
    // call on as if it were whole.
    const model = chat(api).bindTools([getWeather]);
    await assert.rejects(async () => await model.invoke("[[cut]] weather?"), IncompleteToolCallError);
    await assert.rejects(async () => await collect(await model.stream("[[cut]] weather?")), IncompleteToolCallError);
    await assert.rejects(
      async () => await chat(api, { streaming: true }).bindTools([getWeather]).invoke("[[cut]] weather?"),
      /maxTokens/,
    );
  }));

test("an agent does not run a tool call that was cut off", () =>
  withApi(async (api) => {
    const ran: string[] = [];
    const record = tool(
      async ({ city }: { city: string }) => {
        ran.push(city);
        return "Sunny";
      },
      { name: "get_weather", description: "Look up the weather in a city.", schema: z.object({ city: z.string() }) },
    );
    const agent = createAgent({ model: chat(api, { streaming: true }), tools: [record] });
    await assert.rejects(
      async () => await agent.invoke({ messages: [{ role: "user", content: "[[cut]] Weather in Lisbon?" }] }),
      /output limit/,
    );
    assert.deepEqual(ran, []);
  }));

test("a stream that fails after it started is an error", () =>
  withApi(async (api) => {
    const seen: string[] = [];
    await assert.rejects(async () => {
      for await (const chunk of await chat(api).stream("[[interrupted]]")) seen.push(chunk.text);
    }, /The response was interrupted/);
    assert.equal(seen.join(""), "This ");
    assert.equal(api.requests.length, 1);
  }));

test("a history written by another provider is accepted", () =>
  withApi(async (api) => {
    // Other providers use tool call ids the API refuses, and repeat them.
    const odd = "toolu:01/A b";
    const history = [
      new HumanMessage("Weather in Lisbon?"),
      new AIMessage({ content: "", tool_calls: [{ name: "get_weather", args: { city: "Lisbon" }, id: odd }] }),
      new ToolMessage({ content: "Sunny in Lisbon.", tool_call_id: odd }),
      new AIMessage("It is sunny in Lisbon."),
      new HumanMessage("And in Porto?"),
      new AIMessage({ content: "", tool_calls: [{ name: "get_weather", args: { city: "Porto" }, id: odd }] }),
      new ToolMessage({ content: "Rain in Porto.", tool_call_id: odd }),
    ];
    const answer = await chat(api).bindTools([getWeather]).invoke(history);
    assert.equal(answer.content, "Tool result received: Rain in Porto.");
  }));

test("tool choice", () =>
  withApi(async (api) => {
    await chat(api).bindTools([getWeather], { tool_choice: "any" }).invoke("hi");
    assert.equal(api.last.body.tool_choice, "required");
    await chat(api).bindTools([getWeather], { tool_choice: "get_weather", parallel_tool_calls: false }).invoke("hi");
    assert.deepEqual(api.last.body.tool_choice, { type: "function", function: { name: "get_weather" } });
    assert.equal(api.last.body.parallel_tool_calls, false);
  }));

test("strict tools are sent without strict and say so", () =>
  withApi(async (api) => {
    const warnings: string[] = [];
    const model = chat(api, {}, warnings).bindTools([getWeather], { strict: true });
    assert.equal((await model.invoke("[[tool]] weather?")).tool_calls!.length, 1);
    assert.equal("strict" in api.last.body.tools[0].function, false);
    assert.match(warnings[0], /strict/);
  }));

// Agents

test("a LangChain agent runs a tool and answers", () =>
  withApi(async (api) => {
    const agent = createAgent({ model: chat(api), tools: [getWeather], systemPrompt: "Be brief.", name: "researcher" });
    const state = await agent.invoke({ messages: [{ role: "user", content: "[[tool]] Weather in Lisbon?" }] });
    assert.deepEqual(state.messages.map((message) => message.getType()), ["human", "ai", "tool", "ai"]);
    assert.equal(state.messages.at(-1)!.content, "Tool result received: Sunny in test.");
    const [first, second] = api.completions;
    assert.deepEqual(first.messages[0], { role: "system", content: "Be brief." });
    assert.equal(second.messages[2].reasoning_content, REASONING);
    assert.deepEqual(Object.keys(second.messages[3]).sort(), ["content", "role", "tool_call_id"]);
  }));

test("a LangChain agent returns structured output", () =>
  withApi(async (api) => {
    const warnings: string[] = [];
    // LangChain picks the way to ask: with this model, a tool the model must call.
    const byTool = createAgent({ model: chat(api, {}, warnings), tools: [], responseFormat: Joke });
    const first = await byTool.invoke({ messages: [{ role: "user", content: "Tell me a joke" }] });
    assert.deepEqual(first.structuredResponse, JOKE);
    assert.equal("response_format" in api.completions[0], false);

    // Asked for explicitly, the schema goes to the model as a response format.
    const byFormat = createAgent({
      model: chat(api, {}, warnings),
      tools: [getWeather],
      responseFormat: providerStrategy(Joke),
    });
    const second = await byFormat.invoke({ messages: [{ role: "user", content: "Tell me a joke" }] });
    assert.deepEqual(second.structuredResponse, JOKE);
    assert.equal(api.last.body.response_format.type, "json_schema");
    assert.equal("strict" in api.last.body.tools[0].function, false);
    assert.deepEqual(warnings, []);
  }));

// Structured output

for (const method of ["functionCalling", "jsonSchema"] as const) {
  test(`structured output (${method})`, () =>
    withApi(async (api) => {
      const result = await chat(api).withStructuredOutput(Joke, { method, name: "Joke" }).invoke("Tell me a joke");
      assert.deepEqual(result, JOKE);
      const sent = api.last.body;
      if (method === "functionCalling") {
        assert.deepEqual(sent.tool_choice, { type: "function", function: { name: "Joke" } });
        assert.equal("response_format" in sent, false);
      } else {
        assert.equal(sent.response_format.json_schema.name, "Joke");
        assert.equal("tools" in sent, false);
      }
    }));
}

test("structured output is function calling unless told otherwise", () =>
  withApi(async (api) => {
    assert.deepEqual(await chat(api).withStructuredOutput(Joke, { name: "Joke" }).invoke("Tell me a joke"), JOKE);
    assert.equal(api.last.body.tools.length, 1);
  }));

test("structured output in JSON mode, and with the raw message", () =>
  withApi(async (api) => {
    const Answer = z.object({ answer: z.string() });
    const model = chat(api).withStructuredOutput(Answer, { method: "jsonMode", includeRaw: true });
    const result = await model.invoke("Answer in JSON");
    assert.deepEqual(result.parsed, { answer: "ok" });
    assert.ok(AIMessage.isInstance(result.raw));
    assert.deepEqual(api.last.body.response_format, { type: "json_object" });
  }));

// Stop sequences

const STOPPED = "Reply with exactly: Thought: look it up\nObservation: made up\nFinal";

test("stop sequences cut the answer", () =>
  withApi(async (api) => {
    const warnings: string[] = [];
    const message = await chat(api, {}, warnings).invoke(STOPPED, { stop: ["\nObservation:"] });
    assert.equal(message.content, "Thought: look it up");
    assert.equal(message.response_metadata.finish_reason, "stop");
    assert.ok(message.usage_metadata!.total_tokens > 0);
    assert.equal("stop" in api.last.body, false);
    assert.match(warnings[0], /stop sequences/);
  }));

test("stop sequences set on the model", () =>
  withApi(async (api) => {
    const message = await chat(api, { stopSequences: ["\nObservation:"] }).invoke(STOPPED);
    assert.equal(message.content, "Thought: look it up");
    assert.equal("stop" in api.last.body, false);
  }));

test("stop sequences cut a stream and still report usage", () =>
  withApi(async (api) => {
    const tokens: string[] = [];
    const callbacks = [{ handleLLMNewToken: (token: string) => void tokens.push(token) }];
    const stream = await chat(api).stream(STOPPED, { stop: ["\nObservation:"], callbacks });
    const { whole } = await collect(stream);
    assert.equal(whole.content, "Thought: look it up");
    assert.equal(tokens.join(""), "Thought: look it up");
    assert.equal(whole.response_metadata.finish_reason, "stop");
    assert.ok(whole.usage_metadata!.total_tokens > 0);
  }));

test("a stream without its stop sequence arrives whole", () =>
  withApi(async (api) => {
    const text = "a\nObstacle ahead\nOb";
    const { whole } = await collect(await chat(api).stream(`Reply with exactly: ${text}`, { stop: ["\nObservation:"] }));
    assert.equal(whole.content, text);
  }));

// Settings the API does not take

test("settings the API does not take are left out with a warning", () =>
  withApi(async (api) => {
    const warnings: string[] = [];
    const model = chat(api, { frequencyPenalty: 0.5, presencePenalty: 0.1, user: "u1" }, warnings);
    assert.equal((await model.invoke("Reply with exactly: ok", { seed: 7 })).content, "ok");
    assert.deepEqual(Object.keys(api.last.body).sort(), ["messages", "model", "stream"]);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /`frequency_penalty`, `presence_penalty`, `seed`/);
  }));

test("settings that would change the shape of the answer are refused", () =>
  withApi(async (api) => {
    await assert.rejects(chat(api, { n: 2 }).invoke("hi"), /one answer/);
    await assert.rejects(chat(api, { logprobs: true }).invoke("hi"), /log probabilities/);
    assert.equal(api.requests.length, 0);
  }));

// Errors

test("a wrong key, no credit, and a failed request sent once", () =>
  withApi(async (api) => {
    await assert.rejects(chat(api, { apiKey: "not-the-key" }).invoke("hi"), (error: any) => {
      assert.equal(error.status, 401);
      assert.match(error.message, /Provide a valid Oathbreaker API key/);
      return true;
    });
    await assert.rejects(chat(api, { apiKey: NO_CREDIT_KEY }).invoke("hi"), (error: any) => {
      assert.equal(error.status, 402);
      assert.equal(error.code, "insufficient_credit");
      return true;
    });
    await assert.rejects(chat(api, { apiKey: RATE_LIMITED_KEY }).invoke("hi"), (error: any) => error.status === 429);
    await assert.rejects(chat(api).invoke("[[down]]"), (error: any) => error.status === 503);
    assert.equal(api.requests.length, 4);
  }));

test("a request that is too long is a context overflow", () =>
  withApi(async (api) => {
    for (const marker of ["[[context]]", "[[large]]"]) {
      await assert.rejects(chat(api).invoke(marker), (error: unknown) => ContextOverflowError.isInstance(error));
    }
    await assert.rejects(
      async () => collect(await chat(api).stream("[[context]]")),
      (error: unknown) => ContextOverflowError.isInstance(error),
    );
  }));
