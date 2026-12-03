import { describe, expect, it } from "vitest";

import {
  addSpan,
  codePointLength,
  codePointToUtf16,
  removeSpan,
  shiftTextSpans,
  sortSpans,
  spanRuns,
  spansAt,
  toggleSpan,
  utf16ToCodePoint,
  type TextSpan,
} from "./textSpans";

const sp = (offset: number, length: number, tag_id = "t"): TextSpan => ({
  tag_id,
  offset,
  length,
});

describe("code point conversion", () => {
  const text = "a\u{13000}b\u{1F600}c";

  it("counts code points, not UTF-16 units", () => {
    expect(text.length).toBe(7);
    expect(codePointLength(text)).toBe(5);
    expect(codePointLength("")).toBe(0);
  });

  it("converts UTF-16 indices to code point indices", () => {
    expect(utf16ToCodePoint(text, 0)).toBe(0);
    expect(utf16ToCodePoint(text, 1)).toBe(1);
    expect(utf16ToCodePoint(text, 3)).toBe(2);
    expect(utf16ToCodePoint(text, 5)).toBe(4);
    expect(utf16ToCodePoint(text, 7)).toBe(5);
    expect(utf16ToCodePoint(text, 99)).toBe(5);
    expect(utf16ToCodePoint(text, -4)).toBe(0);
  });

  it("converts code point indices to UTF-16 indices", () => {
    expect(codePointToUtf16(text, 0)).toBe(0);
    expect(codePointToUtf16(text, 1)).toBe(1);
    expect(codePointToUtf16(text, 2)).toBe(3);
    expect(codePointToUtf16(text, 4)).toBe(6);
    expect(codePointToUtf16(text, 5)).toBe(7);
    expect(codePointToUtf16(text, 99)).toBe(7);
    expect(codePointToUtf16(text, -1)).toBe(0);
  });

  it("rounds an index inside a surrogate pair up", () => {
    expect(utf16ToCodePoint(text, 2)).toBe(2);
  });
});

describe("shiftTextSpans", () => {
  it("returns equal copies when the text is unchanged", () => {
    const spans = [sp(1, 2)];
    const out = shiftTextSpans("abcd", "abcd", spans);
    expect(out).toEqual(spans);
    expect(out[0]).not.toBe(spans[0]);
  });

  it("keeps a span before the change and shifts one after it", () => {
    // "abcdef" -> "abcdXXef": insert XX at 4
    const out = shiftTextSpans("abcdef", "abcdXXef", [sp(0, 2), sp(4, 2)]);
    expect(out).toEqual([sp(0, 2), sp(6, 2)]);
  });

  it("shifts left after a deletion before the span", () => {
    expect(shiftTextSpans("abcdef", "cdef", [sp(3, 2)])).toEqual([sp(1, 2)]);
  });

  it("grows a span when typing strictly inside it", () => {
    expect(shiftTextSpans("abcd", "abXcd", [sp(1, 3)])).toEqual([sp(1, 4)]);
  });

  it("does not join text inserted at the span start", () => {
    expect(shiftTextSpans("abcd", "aXbcd", [sp(1, 2)])).toEqual([sp(2, 2)]);
  });

  it("does not join text inserted at the span end", () => {
    expect(shiftTextSpans("abcd", "abcXd", [sp(1, 2)])).toEqual([sp(1, 2)]);
  });

  it("handles insertion at 0 and at the end of the text", () => {
    expect(shiftTextSpans("ab", "Xab", [sp(0, 2)])).toEqual([sp(1, 2)]);
    expect(shiftTextSpans("ab", "abX", [sp(0, 2)])).toEqual([sp(0, 2)]);
  });

  it("shrinks a span when deleting inside it", () => {
    expect(shiftTextSpans("abcdef", "abef", [sp(1, 4)])).toEqual([sp(1, 2)]);
  });

  it("shrinks from the right when the deletion overlaps the span end", () => {
    expect(shiftTextSpans("abcdef", "abef", [sp(0, 4)])).toEqual([sp(0, 2)]);
  });

  it("shrinks from the left when the deletion overlaps the span start", () => {
    // delete "bc": span [2,5) = "cde" keeps "de" at offset 1
    expect(shiftTextSpans("abcdef", "adef", [sp(2, 3)])).toEqual([sp(1, 2)]);
  });

  it("drops a span whose characters are all deleted", () => {
    expect(shiftTextSpans("abcdef", "aef", [sp(1, 3), sp(4, 1)])).toEqual([
      sp(1, 1),
    ]);
    expect(shiftTextSpans("abcdef", "adef", [sp(1, 2)])).toEqual([]);
  });

  it("drops a span replaced as a whole", () => {
    expect(shiftTextSpans("abcdef", "aXYef", [sp(1, 3)])).toEqual([]);
    expect(shiftTextSpans("abcdef", "aXYZef", [sp(1, 3)])).toEqual([]);
  });

  it("keeps the unreplaced part when a replacement overlaps one side", () => {
    // replace "cd" with "XYZ": span [1,4)="bcd" keeps "b"
    expect(shiftTextSpans("abcdef", "abXYZef", [sp(1, 3)])).toEqual([sp(1, 1)]);
    // span [3,6)="def" keeps "ef", starting after the inserted text
    expect(shiftTextSpans("abcdef", "abcXYZef", [sp(3, 3)])).toEqual([
      sp(6, 2),
    ]);
  });

  it("grows a span that strictly contains a replaced region", () => {
    // replace "cd" with "XYZ" inside [1,5): length 4 - 2 + 3 = 5
    expect(shiftTextSpans("abcdef", "abXYZef", [sp(1, 4)])).toEqual([sp(1, 5)]);
  });

  it("handles a paste over two spans", () => {
    // "aa bb cc" with spans on "aa" [0,2) and "bb" [3,5); select [1,4) and paste "Z"
    const spans = [sp(0, 2, "x"), sp(3, 2, "y")];
    expect(shiftTextSpans("aa bb cc", "aZb cc", spans)).toEqual([
      sp(0, 1, "x"),
      sp(2, 1, "y"),
    ]);
  });

  it("handles a deletion across a span boundary into a nested span", () => {
    const spans = [sp(0, 6, "outer"), sp(2, 2, "inner")];
    // delete [3,5): outer shrinks, inner keeps its first char
    expect(shiftTextSpans("abcdefg", "abcfg", spans)).toEqual([
      sp(0, 4, "outer"),
      sp(2, 1, "inner"),
    ]);
  });

  it("counts offsets in code points for non-BMP text", () => {
    const old = "\u{13000}\u{13001}\u{13002}\u{13003}";
    // type an emoji strictly inside the span [1,3)
    const typed = "\u{13000}\u{13001}\u{1F600}\u{13002}\u{13003}";
    expect(shiftTextSpans(old, typed, [sp(1, 2)])).toEqual([sp(1, 3)]);
    // type a letter before everything
    expect(shiftTextSpans(old, "a" + old, [sp(1, 2)])).toEqual([sp(2, 2)]);
    // delete the first hieroglyph
    expect(shiftTextSpans(old, old.slice(2), [sp(1, 2)])).toEqual([sp(0, 2)]);
  });

  it("limits the suffix so it cannot overlap the prefix", () => {
    // "aa" -> "aaa": prefix 2, suffix 0, pure insertion at 2
    expect(shiftTextSpans("aa", "aaa", [sp(0, 2)])).toEqual([sp(0, 2)]);
    // "aaa" -> "aa": deletion of the last char
    expect(shiftTextSpans("aaa", "aa", [sp(0, 3)])).toEqual([sp(0, 2)]);
  });

  it("keeps input order", () => {
    const out = shiftTextSpans("abcdef", "abcdefg", [
      sp(4, 1, "b"),
      sp(0, 1, "a"),
    ]);
    expect(out.map((s) => s.tag_id)).toEqual(["b", "a"]);
  });
});

describe("add, remove, toggle, query", () => {
  it("adds without duplicating an exact match", () => {
    const once = addSpan([], sp(1, 2));
    expect(addSpan(once, sp(1, 2))).toEqual([sp(1, 2)]);
    expect(addSpan(once, sp(1, 2, "other"))).toHaveLength(2);
    expect(addSpan(once, sp(1, 3))).toHaveLength(2);
  });

  it("removes only the exact match", () => {
    const spans = [sp(1, 2), sp(1, 2, "other"), sp(1, 3)];
    expect(removeSpan(spans, sp(1, 2))).toEqual([sp(1, 2, "other"), sp(1, 3)]);
    expect(removeSpan(spans, sp(9, 1))).toEqual(spans);
  });

  it("toggles", () => {
    const on = toggleSpan([], sp(0, 1));
    expect(on).toEqual([sp(0, 1)]);
    expect(toggleSpan(on, sp(0, 1))).toEqual([]);
  });

  it("finds the spans covering a character", () => {
    const spans = [sp(1, 2, "a"), sp(2, 3, "b"), sp(5, 1, "c")];
    expect(spansAt(spans, 0)).toEqual([]);
    expect(spansAt(spans, 1).map((s) => s.tag_id)).toEqual(["a"]);
    expect(spansAt(spans, 2).map((s) => s.tag_id)).toEqual(["a", "b"]);
    expect(spansAt(spans, 3).map((s) => s.tag_id)).toEqual(["b"]);
    expect(spansAt(spans, 5).map((s) => s.tag_id)).toEqual(["c"]);
    expect(spansAt(spans, 6)).toEqual([]);
  });

  it("sorts by offset, length, then tag id", () => {
    const sorted = sortSpans([
      sp(2, 1, "a"),
      sp(0, 3, "b"),
      sp(0, 2, "z"),
      sp(0, 2, "a"),
    ]);
    expect(sorted).toEqual([
      sp(0, 2, "a"),
      sp(0, 2, "z"),
      sp(0, 3, "b"),
      sp(2, 1, "a"),
    ]);
  });
});

describe("spanRuns", () => {
  it("returns one bare run when there are no spans", () => {
    expect(spanRuns("abc", [])).toEqual([
      { text: "abc", start: 0, end: 3, spans: [] },
    ]);
    expect(spanRuns("", [sp(0, 1)])).toEqual([]);
  });

  it("splits at span boundaries with a constant span set per run", () => {
    const a = sp(1, 3, "a");
    const b = sp(2, 3, "b");
    expect(spanRuns("abcdef", [b, a])).toEqual([
      { text: "a", start: 0, end: 1, spans: [] },
      { text: "b", start: 1, end: 2, spans: [a] },
      { text: "cd", start: 2, end: 4, spans: [a, b] },
      { text: "e", start: 4, end: 5, spans: [b] },
      { text: "f", start: 5, end: 6, spans: [] },
    ]);
  });

  it("uses code point offsets for non-BMP text", () => {
    const s = sp(1, 1);
    const runs = spanRuns("a\u{13000}b", [s]);
    expect(runs.map((r) => r.text)).toEqual(["a", "\u{13000}", "b"]);
    expect(runs[1]).toEqual({
      text: "\u{13000}",
      start: 1,
      end: 2,
      spans: [s],
    });
  });

  it("ignores spans out of range", () => {
    expect(spanRuns("abc", [sp(-1, 2), sp(2, 5), sp(1, 0), sp(3, 1)])).toEqual([
      { text: "abc", start: 0, end: 3, spans: [] },
    ]);
  });
});
