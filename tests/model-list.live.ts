// The model table in this package against the live model list.
//
// `GET https://oathbreaker.ai/v1/models` needs no API key and costs nothing. If
// this test fails, Oathbreaker has added, removed or changed a model and
// `src/models.ts` needs the same change.
import assert from "node:assert/strict";
import { test } from "node:test";

import { API_BASE, MODELS } from "../src/models.js";

test("the model table matches the live model list", async () => {
  const response = await fetch(`${API_BASE}/models`, {
    headers: { "User-Agent": "langchain-oathbreaker-tests" },
    signal: AbortSignal.timeout(30_000),
  });
  assert.equal(response.status, 200);
  const { data } = (await response.json()) as { data: Array<Record<string, any>> };
  const live = Object.fromEntries(data.map((model) => [model.id, [model.context_length, model.max_output_tokens]]));
  assert.deepEqual(live, MODELS);
});
