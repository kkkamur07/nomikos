import { describe, expect, it } from "vitest";

import {
  directionOfScript,
  dominantScript,
  rowDirection,
  scriptFromModelHint,
  scriptOfCodePoint,
  textDirection,
} from "./scriptDirection";

describe("scriptDirection", () => {
  it("names the script of a code point", () => {
    expect(scriptOfCodePoint("ܫ".codePointAt(0) ?? 0)).toBe("syriac");
    expect(scriptOfCodePoint("א".codePointAt(0) ?? 0)).toBe("hebrew");
    expect(scriptOfCodePoint("ع".codePointAt(0) ?? 0)).toBe("arabic");
    expect(scriptOfCodePoint("ἐ".codePointAt(0) ?? 0)).toBe("greek");
    expect(scriptOfCodePoint("ⲁ".codePointAt(0) ?? 0)).toBe("coptic");
    expect(scriptOfCodePoint("Ա".codePointAt(0) ?? 0)).toBe("armenian");
    expect(scriptOfCodePoint("7".codePointAt(0) ?? 0)).toBeNull();
  });

  it("weighs letters to find the dominant script", () => {
    expect(dominantScript("ܫܠܡܐ ܥܠܝܟܘܢ 12 a")).toBe("syriac");
    expect(dominantScript(["καὶ ἐγένετο", "ab"])).toBe("greek");
    expect(dominantScript("12, 13.")).toBeNull();
    expect(dominantScript([])).toBeNull();
  });

  it("reads Syriac, Hebrew and Arabic right to left", () => {
    expect(directionOfScript("syriac")).toBe("rtl");
    expect(directionOfScript("hebrew")).toBe("rtl");
    expect(directionOfScript("arabic")).toBe("rtl");
    expect(directionOfScript("greek")).toBe("ltr");
    expect(textDirection("ܫܠܡܐ ܥܠܝܟܘܢ")).toBe("rtl");
    expect(textDirection("καὶ")).toBe("ltr");
  });

  it("falls back for text without letters", () => {
    expect(textDirection("", "rtl")).toBe("rtl");
    expect(textDirection("123")).toBe("ltr");
  });
});

describe("rowDirection", () => {
  it("lets a row of digits and punctuation keep its own order", () => {
    expect(rowDirection("12.", "rtl")).toBe("auto");
    expect(rowDirection("[3]", "ltr")).toBe("auto");
  });

  it("takes the page direction for an empty row", () => {
    expect(rowDirection("", "rtl")).toBe("rtl");
    expect(rowDirection("   ", "ltr")).toBe("ltr");
  });

  it("follows the letters of a row that has some", () => {
    expect(rowDirection("ܫܠܡܐ 12", "ltr")).toBe("rtl");
    expect(rowDirection("folio 12", "rtl")).toBe("ltr");
  });
});

describe("scriptFromModelHint", () => {
  it("recognises Syriac and other scripts from model names and artifact refs", () => {
    expect(scriptFromModelHint("syriac-ppocr-v1")).toBe("syriac");
    expect(scriptFromModelHint("registry://estrangela-htr")).toBe("syriac");
    expect(scriptFromModelHint("serto-west")).toBe("syriac");
    expect(scriptFromModelHint("greek-calamari-v1")).toBe("greek");
    expect(scriptFromModelHint("hebrew-ms-v2")).toBe("hebrew");
    expect(scriptFromModelHint("arabic-naskh")).toBe("arabic");
    expect(scriptFromModelHint("kraken-default")).toBeNull();
    expect(scriptFromModelHint(null)).toBeNull();
  });
});
