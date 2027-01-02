# langchain-oathbreaker

A LangChain.js chat model for [Oathbreaker AI](https://oathbreaker.ai), a prepaid model API that serves abliterated GLM, DeepSeek and Kimi models through an OpenAI-style Chat Completions endpoint, with streaming, tool calling and reasoning.

```sh
npm install langchain-oathbreaker @langchain/core
export OATHBREAKER_API_KEY="your-api-key"
```

```ts
import { ChatOathbreaker } from "langchain-oathbreaker";

const model = new ChatOathbreaker({ model: "oathbreaker-glm-5.3", maxTokens: 2048 });
const message = await model.invoke("Reply with exactly: Oathbreaker connected.");
console.log(message.content);
```

[Create an account](https://oathbreaker.ai/sign-up), add prepaid credit and create a key in your [dashboard](https://oathbreaker.ai/dashboard). Every request is billed per token at the rates on the [pricing page](https://oathbreaker.ai/pricing). The [uncensored LLM API](https://oathbreaker.ai/uncensored-llm-api) page shows what whole jobs cost, from chat replies to a coding session.

Needs Node.js 22 or newer. The package is an ES module; `require("langchain-oathbreaker")` works from Node.js 22.12.

## Why not `ChatOpenAI` with a base URL

`new ChatOpenAI({ configuration: { baseURL: "https://oathbreaker.ai/v1" }, ... })` works for a plain call. The API accepts a [fixed list of request fields](https://oathbreaker.ai/docs#requests) and refuses a request that carries any other, and LangChain adds such fields in ordinary use. This class sends what the API accepts.

| Situation | `ChatOpenAI` with a base URL | `ChatOathbreaker` |
|---|---|---|
| A tool result goes back to the model, as in every agent that has tools | Refused. LangChain puts the tool's name on the message: `unsupported field: name` | The name is left out |
| A chain or agent passes `stop` | Refused: `unsupported field: stop` | The answer is cut at the stop sequence (see [below](#stop-sequences)) |
| `bindTools(..., { strict: true })`, or an agent that asks for a response format beside tools | Refused: strict tools are not supported | Tools are sent without `strict` |
| `reasoning: { effort }` is set | Not sent, because the model is not one of OpenAI's | Sent for every model, and `"max"` is accepted |
| The reasoning behind a tool call | Kept on the message but not sent back | Sent back with the tool call, as the API asks |
| `seed`, `frequencyPenalty`, `presencePenalty` or `user` is set | Refused | Left out, with a warning where it could matter |
| A streamed answer reaches its output limit in the middle of a tool call | LangChain fills in the end of the arguments, and an agent runs the tool with what arrived | `IncompleteToolCallError`, and the tool is not run |
| A request fails with a server error | Sent up to 7 times by default | Sent once (`maxRetries: 0`). A timeout does not show that nothing was charged |
| `OPENAI_API_KEY`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` or `OPENAI_CUSTOM_HEADERS` is set | The organization, project and custom headers are sent to Oathbreaker. A missing `apiKey` falls back to the OpenAI key | Only `OATHBREAKER_API_KEY` is read, and nothing from the OpenAI settings is sent |

## Models

| Model | Context window | Max output |
|---|---|---|
| `oathbreaker-glm-5.3` | 1,048,576 tokens | 32,768 |
| `oathbreaker-glm-5.4` | 1,048,576 tokens | 32,768 |
| `oathbreaker-glm-5.3-flash` | 1,048,576 tokens | 32,768 |
| `oathbreaker-deepseek-v4.1-flash` | 1,048,576 tokens | 32,768 |
| `oathbreaker-deepseek-v4.1-flash-fast` | 1,048,576 tokens | 32,768 |
| `oathbreaker-deepseek-v4.1-flash-1214` | 1,048,576 tokens | 32,768 |
| `oathbreaker-kimi-k3.1-pro` | 524,288 tokens | 24,576 |
| `oathbreaker-qwen4-35b-a3b` | 524,288 tokens | 24,576 |
| `oathbreaker-hy4.1-flash` | 356,882 tokens | 32,768 |
| `oathbreaker-muse-glimmer-1.5` | 131,072 tokens | 20,480 |

These are the values `GET https://oathbreaker.ai/v1/models` reports, which needs no key. Input and requested output share the window, and the output budget includes reasoning. The class passes these limits to LangChain as the model's profile. A model added after this release works too; LangChain then assumes nothing about its limits.

## Streaming

```ts
for await (const chunk of await model.stream("Explain abliteration in two sentences.")) {
  process.stdout.write(chunk.text);
}
```

The last chunk carries `usage_metadata` for the whole request. The API runs at most 15 generations at once per account and starts at most 60 a minute, so give `batch` a limit: `model.batch(prompts, { maxConcurrency: 5 })`.

## Tool calling

```ts
import { tool } from "@langchain/core/tools";
import { z } from "zod";

const getWeather = tool(async ({ city }) => `It is 21 degrees and sunny in ${city}.`, {
  name: "get_weather",
  description: "Get the current weather in a city.",
  schema: z.object({ city: z.string().describe("The city, such as Lisbon") }),
});

const modelWithTools = model.bindTools([getWeather]);
const asked = await modelWithTools.invoke("What is the weather in Lisbon?");
console.log(asked.tool_calls);
```

The API returns tool calls and does not run your tools. It does not enforce tool schemas either, so check the arguments before you act on them; a LangChain tool validates its own. Hosted tools such as web search are not offered.

An answer that reaches its output limit while the model is still writing a tool call throws `IncompleteToolCallError`, streamed or not, and the call is not passed on. The [API reference](https://oathbreaker.ai/docs#streaming) says never to run an incomplete tool call. Raise `maxTokens`, or lower `reasoningEffort`, because reasoning counts towards the same limit.

Agents work the same way (`npm install langchain`):

```ts
import { createAgent } from "langchain";

const agent = createAgent({ model, tools: [getWeather] });
const state = await agent.invoke({
  messages: [{ role: "user", content: "What is the weather in Lisbon?" }],
});
console.log(state.messages.at(-1)?.content);
```

## Structured output

```ts
const Capital = z
  .object({
    country: z.string().describe("The country asked about"),
    capital: z.string().describe("Its capital city"),
  })
  .describe("The capital of a country.");

const structured = model.withStructuredOutput(Capital, { name: "Capital" });
console.log(await structured.invoke("What is the capital of Portugal?"));
```

By default the schema is bound as a tool that the model must call, and the result is checked against your schema. `method: "jsonSchema"` sends the schema as `response_format` instead, and `method: "jsonMode"` asks for a JSON object. With those two the API passes the request on to the model and does not check the answer, so a reply that does not fit the schema throws a parsing error; pass `includeRaw: true` to get the raw message back as well.

## Reasoning

Every model reasons before it answers, and reasoning cannot be turned off. Set how much with `reasoningEffort`: `"low"`, `"high"` or `"max"`.

```ts
const thinker = new ChatOathbreaker({
  model: "oathbreaker-glm-5.3",
  maxTokens: 8192,
  reasoningEffort: "high",
});
const answer = await thinker.invoke("How many prime numbers are there below 100?");
console.log(answer.additional_kwargs.reasoning_content);
console.log(answer.content);
```

Reasoning and the answer share `maxTokens`. If reasoning uses the budget up, `response_metadata.finish_reason` is `"length"` and the content can be empty, so set `maxTokens` with room for both. The API uses 8,192 when you set none. Reasoning tokens are billed as output and reported in `usage_metadata.output_token_details.reasoning`.

## Stop sequences

The API has no stop sequences. When `stop` is passed, on the model or on a call, this class cuts the answer at the first stop sequence after it arrives, for streamed answers too. The model does not stop early: it writes its whole answer, and the account pays for all of it. `maxTokens` limits how much that can be. Agents that use tool calling need no stop sequences.

## What happens to settings the API does not take

| Setting | What this class does |
|---|---|
| `name` on a message, `user`, `metadata`, `store`, `service_tier`, prompt cache settings | Left out |
| `seed`, `frequencyPenalty`, `presencePenalty`, `logitBias` and any other field the API does not list | Left out, with a warning |
| `strict: true` on tools | Tools are sent without `strict`, with a warning if you asked for it yourself |
| `stop` | Applied to the answer after it arrives, with a warning about the cost |
| `n` above 1, `logprobs`, the old `functions` format, images, audio and files in messages | `UnsupportedByOathbreaker`, thrown before anything is sent |

Each distinct warning is printed once with `console.warn`. To handle them yourself, pass `onWarning`:

```ts
const quiet = new ChatOathbreaker({ model: "oathbreaker-glm-5.3", onWarning: () => {} });
```

## Settings

| Setting | Default | Notes |
|---|---|---|
| `model` | required | One of the models above |
| `apiKey` | `OATHBREAKER_API_KEY` | Creating the model without a key throws |
| `configuration.baseURL` | `OATHBREAKER_BASE_URL`, then `https://oathbreaker.ai/v1` | The host is `oathbreaker.ai`, with no `api.` subdomain |
| `maxTokens` | none; the API uses 8,192 | Covers reasoning and the answer. A value above the model's maximum is lowered to it |
| `reasoningEffort` | none; the API chooses | `"low"`, `"high"` or `"max"` |
| `temperature`, `topP` | none | 0 to 2, and 0 to 1 |
| `timeout` | `650000` | Milliseconds. A generation can run for up to ten minutes |
| `maxRetries` | `0` | [Check usage](https://oathbreaker.ai/docs#errors) before you repeat a request that timed out |

Errors are the OpenAI SDK's, with `status`, `code` and the API's own message and `request_id`: 401 for a wrong key, 402 with `code === "insufficient_credit"` when the account has no credit, 429 for a rate limit. A request that is too long for the model throws LangChain's `ContextOverflowError`.

## Not offered

- **Embeddings.** Oathbreaker serves chat models only. For retrieval, take the embedding model from another provider.
- **Images, audio and files.** This class sends and receives text. Every model except `oathbreaker-glm-5.3` and `oathbreaker-hy4.1-flash` also reads images when you call the API directly.
- **The Responses API through this class.** Oathbreaker has a Responses endpoint for Codex; this class always uses Chat Completions.

## Tests

```sh
npm install
npm test
```

The tests run against a local stand-in for the API (`tests/mock-api.ts`) that refuses what the API reference says the API refuses. They never leave your computer, and they say nothing about model quality or speed.

```sh
npx tsx --test tests/model-list.live.ts
OATHBREAKER_API_KEY="your-api-key" npm run test:live
```

The first command compares the model table with the live model list; it needs no key and costs nothing. The second sends real requests and **spends credit**.

Checked with `@langchain/openai` 1.8.5, `@langchain/core` 1.5.1, `langchain` 1.6.8 and `openai` 7.66.0 on Node.js 22.

## License

MIT. Oathbreaker AI is operated by Formacha LLC. Oathbreaker operates the API and billing, not the development of the underlying models.
