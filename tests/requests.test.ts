// What a request looks like after it is shaped for Oathbreaker's API.
import assert from "node:assert/strict";
import { test } from "node:test";

import { shapeMessages, shapeRequest, UnsupportedByOathbreaker } from "../src/requests.js";
import { check } from "./mock-api.js";

const MODEL = "oathbreaker-glm-5.3";
const USER = { role: "user", content: "hi" };
const WEATHER = {
  type: "function",
  function: {
    name: "get_weather",
    description: "Get the weather.",
    parameters: { type: "object", properties: { city: { type: "string" } } },
  },
};

type Json = Record<string, any>;

/** Shape a request and return it with the warnings it gave. */
function shape(fields: Json = {}, reasoning?: Map<string, string>): { request: Json; stops: string[]; warnings: string[] } {
  const warnings: string[] = [];
  const shaped = shapeRequest({ model: MODEL, messages: [USER], ...fields }, (m) => warnings.push(m), reasoning);
  return { ...shaped, warnings };
}

/** Shape a request and fail if doing so warns. */
function quiet(fields: Json = {}): Json {
  const { request, warnings } = shape(fields);
  assert.deepEqual(warnings, []);
  return request;
}

const call = (id = "call_1", args: unknown = '{"city":"Lisbon"}'): Json => ({
  id,
  type: "function",
  function: { name: "get_weather", arguments: args },
});

const toolTurn = (id = "call_1"): Json[] => [
  { role: "user", content: "weather?" },
  { role: "assistant", content: null, tool_calls: [call(id)] },
  { role: "tool", content: "sunny", tool_call_id: id },
];

test("a plain request is left alone", () => {
  const request = quiet({ max_tokens: 256, temperature: 0.2, top_p: 0.9, reasoning_effort: "high", stream: false });
  assert.deepEqual(request, {
    model: MODEL,
    max_tokens: 256,
    temperature: 0.2,
    top_p: 0.9,
    reasoning_effort: "high",
    stream: false,
    messages: [USER],
  });
  check(request);
});

test("fields that are undefined or null are not sent", () => {
  const request = quiet({ tools: undefined, tool_choice: null, max_tokens: undefined, response_format: null });
  assert.deepEqual(Object.keys(request).sort(), ["messages", "model"]);
  check(request);
});

test("fields that cannot change the answer are left out quietly", () => {
  const request = quiet({ user: "u1", metadata: { a: "b" }, store: true, service_tier: "auto", prompt_cache_key: "k", n: 1 });
  assert.deepEqual(Object.keys(request).sort(), ["messages", "model"]);
});

test("fields the API does not take are left out with a warning", () => {
  const { request, warnings } = shape({ seed: 7, frequency_penalty: 0.5 });
  assert.deepEqual(Object.keys(request).sort(), ["messages", "model"]);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /`frequency_penalty`, `seed`/);
  check(request);
});

test("settings that would change the shape of the answer are refused", () => {
  for (const fields of [{ n: 2 }, { logprobs: true }, { top_logprobs: 3 }, { functions: [{ name: "f" }] }, { function_call: "auto" }]) {
    assert.throws(() => shape(fields), UnsupportedByOathbreaker, JSON.stringify(fields));
  }
});

test("stop sequences are taken out and handed back", () => {
  assert.deepEqual(shape({ stop: ["a", "", "b"] }).stops, ["a", "b"]);
  assert.deepEqual(shape({ stop: "END" }).stops, ["END"]);
  assert.deepEqual(shape({ stop: undefined }).stops, []);
  assert.equal("stop" in shape({ stop: ["a"] }).request, false);
  assert.deepEqual(shape({ stop: ["a"] }).warnings, []);
});

test("two output budgets become the smaller one", () => {
  const request = quiet({ max_tokens: 500, max_completion_tokens: 100 });
  assert.equal(request.max_tokens, 100);
  assert.equal("max_completion_tokens" in request, false);
  check(request);
});

test("stream options go only with a stream", () => {
  assert.equal("stream_options" in quiet({ stream: false, stream_options: { include_usage: true } }), false);
  assert.deepEqual(quiet({ stream: true, stream_options: { include_usage: true } }).stream_options, { include_usage: true });
});

// Messages

test("only the message fields the API takes are sent", () => {
  const messages = [
    { role: "system", content: "be brief", name: "sys" },
    { role: "user", content: "hi", name: "ada" },
    { role: "assistant", content: "hello", refusal: "no", audio: { id: "a" }, x: 1 },
    { role: "user", content: "bye" },
  ];
  assert.deepEqual(quiet({ messages }).messages, [
    { role: "system", content: "be brief" },
    { role: "user", content: "hi" },
    { role: "assistant", content: "hello" },
    { role: "user", content: "bye" },
  ]);
});

test("a developer message is sent as a system message", () => {
  assert.deepEqual(shapeMessages([{ role: "developer", content: "x" }]), [{ role: "system", content: "x" }]);
});

test("text parts are joined", () => {
  const message = { role: "user", content: [{ type: "text", text: "one " }, { type: "text", text: "two" }] };
  assert.deepEqual(quiet({ messages: [message] }).messages, [{ role: "user", content: "one two" }]);
});

test("content that is not text is refused", () => {
  const parts = [
    { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
    { type: "input_audio", input_audio: { data: "AAAA", format: "mp3" } },
    { type: "file", file: { file_id: "f1" } },
  ];
  for (const part of parts) {
    const message = { role: "user", content: [{ type: "text", text: "what is this?" }, part] };
    assert.throws(() => shape({ messages: [message] }), /text only/);
  }
});

test("roles and formats the API does not have are refused", () => {
  const messages = [
    { role: "function", name: "add", content: "3" },
    { role: "critic", content: "x" },
    { role: "assistant", content: null, function_call: { name: "add", arguments: "{}" } },
  ];
  for (const message of messages) {
    assert.throws(() => shape({ messages: [USER, message] }), UnsupportedByOathbreaker);
  }
});

test("a tool conversation is sent in the form the API takes", () => {
  const request = quiet({ messages: toolTurn(), tools: [WEATHER] });
  assert.deepEqual(request.messages, toolTurn());
  check(request);
});

test("reasoning is sent back with tool calls only", () => {
  const messages = [USER, { role: "assistant", content: "hello" }, ...toolTurn()];
  const { request } = shape({ messages, tools: [WEATHER] }, new Map([["call_1", "Need the weather."]]));
  assert.deepEqual(request.messages[1], { role: "assistant", content: "hello" });
  assert.equal(request.messages[3].reasoning_content, "Need the weather.");
  check(request);
});

test("tool call ids the API would refuse are rewritten on both sides", () => {
  const request = quiet({ messages: toolTurn("toolu:01/A b"), tools: [WEATHER] });
  assert.equal(request.messages[1].tool_calls[0].id, "toolu_01_A_b");
  assert.equal(request.messages[2].tool_call_id, "toolu_01_A_b");
  check(request);
});

test("a tool call id used twice is made unique", () => {
  const messages = [...toolTurn(), { role: "assistant", content: "It is sunny." }, ...toolTurn()];
  const request = quiet({ messages, tools: [WEATHER] });
  assert.deepEqual([request.messages[1].tool_calls[0].id, request.messages[2].tool_call_id], ["call_1", "call_1"]);
  assert.deepEqual([request.messages[5].tool_calls[0].id, request.messages[6].tool_call_id], ["call_1_2", "call_1_2"]);
  check(request);
});

test("half-written tool arguments in a history do not block the conversation", () => {
  const messages = toolTurn();
  messages[1].tool_calls = [call("call_1", '{"city": "Lis')];
  const request = quiet({ messages, tools: [WEATHER] });
  assert.equal(request.messages[1].tool_calls[0].function.arguments, "{}");
  check(request);
});

test("a structured tool result is sent as JSON", () => {
  const messages = toolTurn();
  messages[2].content = [{ type: "json", value: { temp: 21 } }];
  const request = quiet({ messages, tools: [WEATHER] });
  assert.deepEqual(JSON.parse(request.messages[2].content), [{ type: "json", value: { temp: 21 } }]);
  check(request);
});

// Tools

test("tools are sent as plain function definitions", () => {
  const tool = { ...WEATHER, defer_loading: true };
  const request = quiet({ tools: [tool], tool_choice: "auto", parallel_tool_calls: false });
  assert.deepEqual(request.tools, [WEATHER]);
  assert.equal(request.tool_choice, "auto");
  assert.equal(request.parallel_tool_calls, false);
  check(request);
});

test("strict tools are sent without strict and say so", () => {
  const strict = { type: "function", function: { ...WEATHER.function, strict: true } };
  const { request, warnings } = shape({ tools: [strict] });
  assert.deepEqual(request.tools, [WEATHER]);
  assert.match(warnings[0], /`get_weather`/);
  check(request);
});

test("strict tools beside a response format are not worth a warning", () => {
  // LangChain's agents mark every tool strict when they ask for a response
  // format, because OpenAI requires it. Nobody chose it, so nobody is warned.
  const strict = { type: "function", function: { ...WEATHER.function, strict: true } };
  const request = quiet({ tools: [strict], response_format: { type: "json_object" } });
  assert.deepEqual(request.tools, [WEATHER]);
  check(request);
});

test("strict false is kept", () => {
  const relaxed = { type: "function", function: { ...WEATHER.function, strict: false } };
  const request = quiet({ tools: [relaxed] });
  assert.equal(request.tools[0].function.strict, false);
  check(request);
});

test("tools that are not functions are refused", () => {
  assert.throws(() => shape({ tools: [{ type: "web_search" }] }), /web_search/);
});

test("without tools there is no tool choice", () => {
  const request = quiet({ tools: [], tool_choice: "auto", parallel_tool_calls: true });
  assert.deepEqual(Object.keys(request).sort(), ["messages", "model"]);
});

test("any means required", () => {
  assert.equal(quiet({ tools: [WEATHER], tool_choice: "any" }).tool_choice, "required");
});

// Response formats

test("response formats keep what the API takes", () => {
  assert.deepEqual(quiet({ response_format: { type: "json_object" } }).response_format, { type: "json_object" });
  const schema = { type: "object", properties: {} };
  const given = { type: "json_schema", json_schema: { name: "Response[Joke] v2", schema, strict: true, x: 1 } };
  const request = quiet({ response_format: given });
  assert.deepEqual(request.response_format, {
    type: "json_schema",
    json_schema: { name: "Response_Joke__v2", schema, strict: true },
  });
  check(request);
});

test("a long description is shortened to what the API takes", () => {
  const schema = { type: "object", properties: {} };
  const given = { type: "json_schema", json_schema: { name: "joke", schema, description: "é".repeat(2000) } };
  const sent = quiet({ response_format: given }).response_format.json_schema;
  assert.equal(Buffer.byteLength(sent.description), 1024);
  check({ model: MODEL, messages: [USER], response_format: { type: "json_schema", json_schema: sent } });
});

test("response formats the API does not have are refused", () => {
  for (const value of [{ type: "text" }, "json", { type: "json_schema" }]) {
    assert.throws(() => shape({ response_format: value }), /response_format/);
  }
});
