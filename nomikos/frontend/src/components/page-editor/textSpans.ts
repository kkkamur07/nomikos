/** An inline tag span. Offset and length count Unicode code points. */
export type TextSpan = { tag_id: string; offset: number; length: number };

export function codePointLength(text: string): number {
  return Array.from(text).length;
}

/**
 * Code point index of a UTF-16 index (a DOM or textarea selection index).
 * Clamped to the text; an index inside a surrogate pair counts that pair as
 * one, so it rounds up to the code point's end.
 */
export function utf16ToCodePoint(text: string, utf16Index: number): number {
  const end = Math.max(0, Math.min(utf16Index, text.length));
  return codePointLength(text.slice(0, end));
}

/** UTF-16 index of a code point index. Clamped to the text. */
export function codePointToUtf16(text: string, cpIndex: number): number {
  if (cpIndex <= 0) return 0;
  let units = 0;
  let seen = 0;
  for (const ch of text) {
    if (seen >= cpIndex) break;
    units += ch.length;
    seen += 1;
  }
  return units;
}

export function sortSpans(spans: TextSpan[]): TextSpan[] {
  return [...spans].sort(
    (a, b) =>
      a.offset - b.offset ||
      a.length - b.length ||
      (a.tag_id < b.tag_id ? -1 : a.tag_id > b.tag_id ? 1 : 0),
  );
}

function sameSpan(a: TextSpan, b: TextSpan): boolean {
  return (
    a.tag_id === b.tag_id && a.offset === b.offset && a.length === b.length
  );
}

export function addSpan(spans: TextSpan[], span: TextSpan): TextSpan[] {
  if (spans.some((s) => sameSpan(s, span))) return [...spans];
  return [...spans, { ...span }];
}

export function removeSpan(spans: TextSpan[], span: TextSpan): TextSpan[] {
  return spans.filter((s) => !sameSpan(s, span));
}

export function toggleSpan(spans: TextSpan[], span: TextSpan): TextSpan[] {
  return spans.some((s) => sameSpan(s, span))
    ? removeSpan(spans, span)
    : addSpan(spans, span);
}

/** Spans covering the character at `cpOffset` (offset <= cpOffset < end). */
export function spansAt(spans: TextSpan[], cpOffset: number): TextSpan[] {
  return spans.filter(
    (s) => s.offset <= cpOffset && cpOffset < s.offset + s.length,
  );
}

/**
 * Re-anchor spans after the text changed from `oldText` to `newText`.
 *
 * The change is the code point diff by common prefix, then common suffix
 * (limited so the two never overlap). That leaves the old region [a, b) that
 * was removed or replaced and `n` inserted code points at a. For a span
 * [o, e):
 *  - e <= a (entirely before the change): unchanged. Text inserted exactly at
 *    its end does not join it.
 *  - o >= b (entirely after the change): shifted by the length delta. Text
 *    inserted exactly at its start does not join it.
 *  - otherwise it overlaps the change and keeps only its surviving characters
 *    [o, a) and [b, e). If both sides survive (o < a and e > b) the inserted
 *    text lies strictly inside and the span grows to include it (a pure
 *    insertion strictly inside a span is this case with a == b). If only the
 *    left side survives the span ends at a; if only the right side survives it
 *    starts after the inserted text; if nothing survives it is dropped.
 * Output keeps the input order, minus dropped spans.
 */
export function shiftTextSpans(
  oldText: string,
  newText: string,
  spans: TextSpan[],
): TextSpan[] {
  if (oldText === newText) return spans.map((s) => ({ ...s }));
  const oldCps = Array.from(oldText);
  const newCps = Array.from(newText);
  const limit = Math.min(oldCps.length, newCps.length);
  let a = 0;
  while (a < limit && oldCps[a] === newCps[a]) a += 1;
  let suffix = 0;
  while (
    suffix < limit - a &&
    oldCps[oldCps.length - 1 - suffix] === newCps[newCps.length - 1 - suffix]
  ) {
    suffix += 1;
  }
  const b = oldCps.length - suffix;
  const inserted = newCps.length - suffix - a;
  const delta = newCps.length - oldCps.length;

  const out: TextSpan[] = [];
  for (const span of spans) {
    const o = span.offset;
    const e = span.offset + span.length;
    if (e <= a) {
      out.push({ ...span });
    } else if (o >= b) {
      out.push({ ...span, offset: o + delta });
    } else {
      const left = Math.max(0, a - o);
      const right = Math.max(0, e - b);
      if (left === 0 && right === 0) continue;
      if (left > 0 && right > 0) {
        out.push({ ...span, length: left + inserted + right });
      } else if (left > 0) {
        out.push({ ...span, length: left });
      } else {
        out.push({ ...span, offset: a + inserted, length: right });
      }
    }
  }
  return out;
}

export type SpanRun = {
  text: string;
  start: number;
  end: number;
  spans: TextSpan[];
};

/**
 * Split `text` into consecutive runs (code point offsets, covering the whole
 * text) where the set of covering spans is constant. Spans out of range
 * (negative offset, length < 1, or past the end) are ignored. Each run's spans
 * are sorted with `sortSpans`.
 */
export function spanRuns(text: string, spans: TextSpan[]): SpanRun[] {
  const cps = Array.from(text);
  const total = cps.length;
  if (total === 0) return [];
  const valid = spans.filter(
    (s) =>
      Number.isInteger(s.offset) &&
      Number.isInteger(s.length) &&
      s.offset >= 0 &&
      s.length >= 1 &&
      s.offset + s.length <= total,
  );
  const cuts = new Set<number>([0, total]);
  for (const s of valid) {
    cuts.add(s.offset);
    cuts.add(s.offset + s.length);
  }
  const points = [...cuts].sort((x, y) => x - y);
  const runs: SpanRun[] = [];
  for (let i = 0; i < points.length - 1; i += 1) {
    const start = points[i];
    const end = points[i + 1];
    runs.push({
      text: cps.slice(start, end).join(""),
      start,
      end,
      spans: sortSpans(
        valid.filter((s) => s.offset <= start && end <= s.offset + s.length),
      ),
    });
  }
  return runs;
}
