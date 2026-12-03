// Stop sequences are applied by this package, so they are tested closely.
import assert from "node:assert/strict";
import { test } from "node:test";

import { cut, stopList, StreamCutter } from "../src/stop.js";

function stream(pieces: string[], stops: string[]): { text: string; found: boolean } {
  const cutter = new StreamCutter(stops);
  let text = pieces.map((piece) => cutter.feed(piece)).join("");
  if (!cutter.found) text += cutter.flush();
  return { text, found: cutter.found };
}

test("stopList accepts what LangChain passes", () => {
  assert.deepEqual(stopList(undefined), []);
  assert.deepEqual(stopList([]), []);
  assert.deepEqual(stopList("END"), ["END"]);
  assert.deepEqual(stopList(["a", "", "b"]), ["a", "b"]);
});

test("cut at the first stop sequence", () => {
  assert.deepEqual(cut("one two three", ["two"]), { text: "one ", found: true });
  assert.deepEqual(cut("one two three", ["three", "two"]), { text: "one ", found: true });
  assert.deepEqual(cut("one two three", ["four"]), { text: "one two three", found: false });
  assert.deepEqual(cut("", ["x"]), { text: "", found: false });
});

test("a stop sequence split over chunks is found", () => {
  assert.deepEqual(stream(["Thought: go\nObs", "ervation: made up"], ["\nObservation:"]), {
    text: "Thought: go",
    found: true,
  });
});

test("text that only looks like a stop sequence is kept", () => {
  assert.deepEqual(stream(["a\nObs", "tacle ahead"], ["\nObservation:"]), {
    text: "a\nObstacle ahead",
    found: false,
  });
});

test("nothing is passed on after the cut", () => {
  const cutter = new StreamCutter(["STOP"]);
  assert.equal(cutter.feed("go STOP now"), "go ");
  assert.equal(cutter.feed(" and more"), "");
  assert.equal(cutter.flush(), "");
});

test("text is not held back longer than needed", () => {
  const cutter = new StreamCutter(["\n\nHuman:"]);
  assert.equal(cutter.feed("Hello"), "Hello");
  assert.equal(cutter.feed(" there\n"), " there");
  assert.equal(cutter.feed("friend"), "\nfriend");
});

test("streaming gives the same text as cutting the whole answer", () => {
  // A small fixed-seed generator, so a failure can be repeated.
  let seed = 12345;
  const random = (limit: number): number => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed % limit;
  };
  const alphabet = "ab\n ";
  const word = (length: number): string =>
    Array.from({ length }, () => alphabet[random(alphabet.length)]).join("");
  for (let round = 0; round < 500; round += 1) {
    const text = word(random(41));
    const stops = Array.from({ length: 1 + random(3) }, () => word(1 + random(4)));
    const pieces: string[] = [];
    for (let at = 0; at < text.length; ) {
      const size = 1 + random(5);
      pieces.push(text.slice(at, at + size));
      at += size;
    }
    assert.deepEqual(stream(pieces, stops), cut(text, stops), JSON.stringify({ text, stops, pieces }));
  }
});
