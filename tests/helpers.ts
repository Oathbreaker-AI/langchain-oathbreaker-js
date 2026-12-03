import { ChatOathbreaker, type ChatOathbreakerInput } from "../src/index.js";
import { MockApi } from "./mock-api.js";

export const MODEL = "oathbreaker-glm-5.3";

// Settings a developer may have exported. A test must not pick them up, and
// must not send a real key or a trace anywhere.
const ENVIRONMENT = [
  "OATHBREAKER_API_KEY",
  "OATHBREAKER_BASE_URL",
  "OPENAI_API_KEY",
  "OPENAI_ADMIN_KEY",
  "OPENAI_API_BASE",
  "OPENAI_BASE_URL",
  "OPENAI_ORG_ID",
  "OPENAI_ORGANIZATION",
  "OPENAI_PROJECT_ID",
  "OPENAI_CUSTOM_HEADERS",
  "LANGSMITH_TRACING",
  "LANGSMITH_API_KEY",
  "LANGSMITH_GATEWAY",
  "LANGCHAIN_TRACING_V2",
  "LANGCHAIN_API_KEY",
];

export function cleanEnvironment(): void {
  for (const name of ENVIRONMENT) delete process.env[name];
}

/** Run `run` with a stand-in for the API that records what it receives. */
export async function withApi<T>(run: (api: MockApi) => Promise<T>): Promise<T> {
  cleanEnvironment();
  const api = await new MockApi().start();
  try {
    return await run(api);
  } finally {
    await api.stop();
    cleanEnvironment();
  }
}

/** A chat model that talks to the stand-in. Its warnings are collected in `warnings`. */
export function chat(api: MockApi, settings: ChatOathbreakerInput = {}, warnings: string[] = []): ChatOathbreaker {
  return new ChatOathbreaker({
    model: MODEL,
    apiKey: api.key,
    onWarning: (message) => warnings.push(message),
    ...settings,
    configuration: { baseURL: api.baseUrl, ...settings.configuration },
  });
}
