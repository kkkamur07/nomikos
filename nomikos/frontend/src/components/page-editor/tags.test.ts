import { describe, expect, it } from "vitest";

import { canonicalTagKey, exactTagMatch, filterTags } from "./tags";

describe("canonicalTagKey", () => {
  it("folds case, spaces, underscores and hyphens to one hyphen", () => {
    expect(canonicalTagKey("Page Number")).toBe("page-number");
    expect(canonicalTagKey("page_number ")).toBe("page-number");
    expect(canonicalTagKey("page-number")).toBe("page-number");
    expect(canonicalTagKey("Nomen  Sacrum")).toBe("nomen-sacrum");
    expect(canonicalTagKey("-_ a - _b __")).toBe("a-b");
  });

  it("normalizes to NFC", () => {
    expect(canonicalTagKey("é")).toBe("é");
  });

  it("refuses reserved keys", () => {
    expect(canonicalTagKey("Structure")).toBeNull();
    expect(canonicalTagKey("Reading Order")).toBe("reading-order");
    expect(canonicalTagKey("readingOrder")).toBeNull();
    expect(canonicalTagKey("split")).toBeNull();
    expect(canonicalTagKey("NOMIKOS")).toBeNull();
  });

  it("refuses empty and forbidden characters", () => {
    expect(canonicalTagKey("")).toBeNull();
    expect(canonicalTagKey("  - _ ")).toBeNull();
    expect(canonicalTagKey("a{b")).toBeNull();
    expect(canonicalTagKey("a}b")).toBeNull();
    expect(canonicalTagKey("a;b")).toBeNull();
    expect(canonicalTagKey("a:b")).toBeNull();
  });

  it("limits the key to 64 code points", () => {
    expect(canonicalTagKey("a".repeat(64))).toBe("a".repeat(64));
    expect(canonicalTagKey("a".repeat(65))).toBeNull();
    expect(canonicalTagKey("\u{1D400}".repeat(64))).not.toBeNull();
  });
});

describe("filterTags", () => {
  const tags = [
    { key: "page-number", name: "Page number" },
    { key: "paragraph", name: "Paragraph" },
    { key: "marginalia", name: "Marginalia" },
    { key: "pagination", name: "Pagination" },
    { key: "heading", name: "Heading" },
  ];

  it("returns everything for an empty query", () => {
    expect(filterTags(tags, "  ")).toEqual(tags);
  });

  it("matches case-insensitively, prefixes first then substrings, stably", () => {
    expect(filterTags(tags, "PAG").map((t) => t.key)).toEqual([
      "page-number",
      "pagination",
    ]);
    expect(filterTags(tags, "ag").map((t) => t.key)).toEqual([
      "page-number",
      "paragraph",
      "pagination",
    ]);
    expect(filterTags(tags, "ar").map((t) => t.key)).toEqual([
      "paragraph",
      "marginalia",
    ]);
  });

  it("matches on the key as well as the name", () => {
    expect(
      filterTags([{ key: "nomen-sacrum", name: "NS" }], "sacr"),
    ).toHaveLength(1);
  });

  it("does not mutate its input", () => {
    const copy = [...tags];
    filterTags(tags, "a");
    expect(tags).toEqual(copy);
  });
});

describe("exactTagMatch", () => {
  const tags = [
    { key: "page-number", name: "Page number" },
    { key: "heading", name: "Heading" },
  ];

  it("finds the tag by canonical key", () => {
    expect(exactTagMatch(tags, "Page_Number ")).toBe(tags[0]);
    expect(exactTagMatch(tags, "heading")).toBe(tags[1]);
  });

  it("returns undefined for no match or an invalid query", () => {
    expect(exactTagMatch(tags, "head")).toBeUndefined();
    expect(exactTagMatch(tags, "")).toBeUndefined();
    expect(exactTagMatch(tags, "a{b")).toBeUndefined();
  });
});
