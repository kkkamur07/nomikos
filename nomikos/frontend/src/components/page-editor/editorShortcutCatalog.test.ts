import { describe, expect, it } from "vitest";

import {
  ariaKeyShortcuts,
  EDITOR_SHORTCUTS,
  formatChord,
  isMacPlatform,
  primaryChord,
  shortcut,
  SHORTCUT_GROUPS,
  shortcutHint,
} from "./editorShortcutCatalog";

/** The approved key map, as each entry should read on both platforms. */
const APPROVED: [id: string, mac: string[], other: string[]][] = [
  ["select", ["Click"], ["Click"]],
  ["select-toggle", ["⇧Click", "⌘Click"], ["Shift+Click", "Ctrl+Click"]],
  ["select-inside", ["⇧Drag"], ["Shift+Drag"]],
  ["select-all", ["⌘A"], ["Ctrl+A"]],
  ["select-clear", ["Esc"], ["Esc"]],
  ["edit-points", ["Double-click"], ["Double-click"]],
  ["exit-points", ["Esc"], ["Esc"]],
  ["move", ["Drag a selected item"], ["Drag a selected item"]],
  ["nudge", ["↑↓←→"], ["↑↓←→"]],
  ["nudge-more", ["⇧↑↓←→"], ["Shift+↑↓←→"]],
  ["delete", ["⌫", "⌦"], ["Backspace", "Delete"]],
  ["undo", ["⌘Z"], ["Ctrl+Z"]],
  ["redo", ["⌘⇧Z"], ["Ctrl+Shift+Z"]],
  ["tool-select", ["V"], ["V"]],
  ["tool-box", ["B"], ["B"]],
  ["tool-polygon", ["P"], ["P"]],
  ["tool-region", ["G"], ["G"]],
  ["tool-cut", ["C", "X"], ["C", "X"]],
  ["tool-merge", ["M", "⌘J"], ["M", "Ctrl+J"]],
  ["transcript", ["T"], ["T"]],
  ["split", ["⌘⇧↵"], ["Ctrl+Shift+Enter"]],
  ["join", ["⌫"], ["Backspace"]],
  ["approve-next", ["⌘↵"], ["Ctrl+Enter"]],
  ["tag", ["⌘K"], ["Ctrl+K"]],
  ["pan", ["Drag", "Space+Drag"], ["Drag", "Space+Drag"]],
  ["page-prev", ["PgUp"], ["PgUp"]],
  ["page-next", ["PgDn"], ["PgDn"]],
  ["sheet", ["?"], ["?"]],
];

describe("editor shortcut catalogue", () => {
  it("says exactly the approved key map, nothing more", () => {
    expect(EDITOR_SHORTCUTS.map((entry) => entry.id)).toEqual(
      APPROVED.map(([id]) => id),
    );
    for (const [id, mac, other] of APPROVED) {
      const { keys } = shortcut(id);
      expect(keys.map((chord) => formatChord(chord, true))).toEqual(mac);
      expect(keys.map((chord) => formatChord(chord, false))).toEqual(other);
    }
  });

  it("has unique ids and a known group for every entry", () => {
    const ids = EDITOR_SHORTCUTS.map((entry) => entry.id);
    expect(new Set(ids).size).toBe(ids.length);
    const groups = new Set(SHORTCUT_GROUPS.map((group) => group.id));
    for (const entry of EDITOR_SHORTCUTS) {
      expect(groups.has(entry.group)).toBe(true);
      expect(entry.keys.length).toBeGreaterThan(0);
    }
  });

  it("throws on an unknown id so a stale reference fails loudly", () => {
    expect(() => shortcut("nope")).toThrow(/Unknown editor shortcut/);
  });
});

describe("formatChord", () => {
  it("glues modifier glyphs on macOS and joins with + elsewhere", () => {
    expect(formatChord(["Mod", "Shift", "Z"], true)).toBe("⌘⇧Z");
    expect(formatChord(["Mod", "Shift", "Z"], false)).toBe("Ctrl+Shift+Z");
    expect(formatChord(["Alt", "Click"], true)).toBe("⌥Click");
    expect(formatChord(["Alt", "Click"], false)).toBe("Alt+Click");
  });
});

describe("isMacPlatform", () => {
  it("prefers userAgentData and falls back to navigator.platform", () => {
    expect(isMacPlatform({ userAgentData: { platform: "macOS" } })).toBe(true);
    expect(isMacPlatform({ platform: "MacIntel" })).toBe(true);
    expect(isMacPlatform({ platform: "iPad" })).toBe(true);
    expect(isMacPlatform({ platform: "Win32" })).toBe(false);
    expect(
      isMacPlatform({
        userAgentData: { platform: "Windows" },
        platform: "MacIntel",
      }),
    ).toBe(false);
    expect(isMacPlatform({ userAgentData: { platform: "" } })).toBe(false);
  });

  it("is false where there is no navigator", () => {
    expect(isMacPlatform({})).toBe(false);
  });
});

describe("hints", () => {
  it("names the tool with its first key", () => {
    expect(shortcutHint("tool-cut", false)).toBe("Cut (C)");
    expect(shortcutHint("tool-merge", true)).toBe("Merge (M)");
    expect(shortcutHint("undo", true)).toBe("Undo (⌘Z)");
    expect(shortcutHint("tool-box", false, "Draw a box")).toBe(
      "Draw a box (B)",
    );
    expect(primaryChord("redo", false)).toBe("Ctrl+Shift+Z");
  });

  it("spells keyboard chords for aria-keyshortcuts, both platforms", () => {
    expect(ariaKeyShortcuts("tool-cut")).toBe("C X");
    expect(ariaKeyShortcuts("tool-merge")).toBe("M Meta+J Control+J");
    expect(ariaKeyShortcuts("split")).toBe(
      "Meta+Shift+Enter Control+Shift+Enter",
    );
    expect(ariaKeyShortcuts("select-clear")).toBe("Escape");
    expect(ariaKeyShortcuts("delete")).toBe("Backspace Delete");
    expect(ariaKeyShortcuts("select-toggle")).toBe("");
  });
});
