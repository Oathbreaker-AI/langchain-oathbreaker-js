// A few real requests, one per feature, on the cheapest model.
//
// Each test sends one or two small requests and spends a fraction of a cent.
// They are skipped unless `OATHBREAKER_API_KEY` is set. Set
// `OATHBREAKER_TEST_MODEL` to run them on another model.
import assert from "node:assert/strict";
import { test } from "node:test";

import { HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { ChatOathbreaker } from "../src/index.js";

const skip = process.env.OATHBREAKER_API_KEY ? false : "OATHBREAKER_API_KEY is not set";
const MODEL = process.env.OATHBREAKER_TEST_MODEL ?? "oathbreaker-glm-5.3-flash";

// Reasoning shares the output budget, so it is not set tight.
const model = (): ChatOathbreaker =>
  new ChatOathbreaker({ model: MODEL, maxTokens: 2048, reasoningEffort: "low", onWarning: () => {} });

const getWeather = tool(async ({ city }: { city: string }) => `It is 21 degrees and sunny in ${city}.`, {
  name: "get_weather",
  description: "Get the current weather in a city.",
  schema: z.object({ city: z.string().describe("The city, such as Lisbon") }),
});

test("invoke", { skip }, async () => {
  const message = await model().invoke("Reply with exactly: Oathbreaker connected.");
  assert.match(message.text, /Oathbreaker connected/);
  assert.equal(message.response_metadata.finish_reason, "stop");
  assert.ok(message.usage_metadata!.total_tokens > 0);
});

test("stream", { skip }, async () => {
  let text = "";
  let total = 0;
  for await (const chunk of await model().stream("Count from 1 to 5, separated by spaces.")) {
    text += chunk.text;
    total = chunk.usage_metadata?.total_tokens ?? total;
  }
  assert.match(text, /3/);
  assert.ok(total > 0);
});

test("a tool conversation", { skip }, async () => {
  const withTools = model().bindTools([getWeather]);
  const question = new HumanMessage("What is the weather in Lisbon? Use the tool.");
  const asked = await withTools.invoke([question]);
  assert.deepEqual(asked.tool_calls?.map((made) => made.name), ["get_weather"]);
  const result = await getWeather.invoke(asked.tool_calls![0]);
  const answer = await withTools.invoke([question, asked, result]);
  assert.match(answer.text, /21/);
});

test("structured output", { skip }, async () => {
  const Capital = z.object({ country: z.string(), capital: z.string() }).describe("The capital of a country.");
  const result = await model().withStructuredOutput(Capital, { name: "Capital" }).invoke("What is the capital of Portugal?");
  assert.match(result.capital.toLowerCase(), /lisbon/);
});

test("a named message and a stop sequence", { skip }, async () => {
  const question = new HumanMessage({ content: "Write the letters A B C D E, separated by spaces.", name: "ada" });
  const message = await model().invoke([question], { stop: ["D"] });
  assert.equal(message.text.includes("D"), false);
  assert.ok(message.text.includes("A"));
});
