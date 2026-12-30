/**
 * The models Oathbreaker serves, with the limits a client should plan with.
 *
 * The limits are the ones `GET https://oathbreaker.ai/v1/models` reports
 * (`context_length` and `max_output_tokens`). That endpoint needs no API key,
 * and `tests/model-list.live.test.ts` compares this table with it.
 */
import type { ModelProfile } from "@langchain/core/language_models/profile";

export const API_BASE = "https://oathbreaker.ai/v1";

/** model id -> [context length in tokens, maximum output tokens] */
export const MODELS: Record<string, readonly [number, number]> = {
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

/**
 * What LangChain should assume about `model`. Empty for a model this release
 * does not know, so a model added after it still works.
 */
export function modelProfile(model: string): ModelProfile {
  const entry = MODELS[model];
  if (!entry) return {};
  return {
    maxInputTokens: entry[0],
    maxOutputTokens: entry[1],
    imageInputs: false,
    audioInputs: false,
    pdfInputs: false,
    videoInputs: false,
    imageOutputs: false,
    audioOutputs: false,
    videoOutputs: false,
    reasoningOutput: true,
    toolCalling: true,
    // The API passes a response format on to the model and does not check the
    // answer. LangChain's agents read this to choose how to ask for structured
    // output, and a tool the model must call is the dependable way.
    structuredOutput: false,
  };
}
