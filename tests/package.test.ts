import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { VERSION } from "../src/index.js";
import { MODELS } from "../src/models.js";
import { ALLOWED_FIELDS } from "../src/requests.js";
import { MODELS as MOCK_MODELS, REQUEST_FIELDS } from "./mock-api.js";

test("the version in the code is the version in package.json", () => {
  const manifest = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  assert.equal(VERSION, manifest.version);
});

test("the package and the stand-in agree on the request fields", () => {
  assert.deepEqual([...ALLOWED_FIELDS].sort(), [...REQUEST_FIELDS].sort());
});

test("the stand-in serves the models this package knows", () => {
  assert.deepEqual(MOCK_MODELS, MODELS);
});
