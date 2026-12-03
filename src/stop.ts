/**
 * Stop sequences, applied to the answer after it arrives.
 *
 * Oathbreaker's API has no `stop` field, and a request that carries one is
 * refused. LangChain code still passes `stop` in places, so this package cuts
 * the answer at the first stop sequence itself. The model does not stop early:
 * it writes its whole answer and the account is charged for all of it.
 */

/** Return the stop sequences as a list, without empty ones. */
export function stopList(stop: unknown): string[] {
  if (typeof stop === "string") return stop ? [stop] : [];
  if (!Array.isArray(stop)) return [];
  return stop.filter((item): item is string => typeof item === "string" && item !== "");
}

/** Cut `text` before the first stop sequence in it. */
export function cut(text: string, stops: readonly string[]): { text: string; found: boolean } {
  let first = -1;
  for (const stop of stops) {
    const index = text.indexOf(stop);
    if (index !== -1 && (first === -1 || index < first)) first = index;
  }
  return first === -1 ? { text, found: false } : { text: text.slice(0, first), found: true };
}

/**
 * Cut a stream of text at the first stop sequence.
 *
 * A stop sequence can arrive split over several chunks, so text that could be
 * the start of one is held back until the next chunk settles it.
 */
export class StreamCutter {
  found = false;
  private held = "";

  constructor(private readonly stops: readonly string[]) {}

  /** Take the next piece of text and return what is safe to pass on. */
  feed(text: string): string {
    if (this.found) return "";
    const result = cut(this.held + text, this.stops);
    this.found = result.found;
    if (this.found) {
      this.held = "";
      return result.text;
    }
    const kept = result.text;
    let hold = 0;
    for (const stop of this.stops) {
      for (let size = Math.min(stop.length - 1, kept.length); size > hold; size -= 1) {
        if (kept.endsWith(stop.slice(0, size))) {
          hold = size;
          break;
        }
      }
    }
    this.held = kept.slice(kept.length - hold);
    return kept.slice(0, kept.length - hold);
  }

  /** Return the text still held back. Call this when the answer has ended. */
  flush(): string {
    const held = this.held;
    this.held = "";
    return held;
  }
}
