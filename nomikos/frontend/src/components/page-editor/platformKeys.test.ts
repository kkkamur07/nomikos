import { afterEach, describe, expect, it, vi } from "vitest";

import {
  isMacPlatform,
  undoAriaKeyshortcuts,
  undoShortcutLabel,
} from "./platformKeys";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("platformKeys", () => {
  it.each([
    ["MacIntel", true],
    ["iPhone", true],
    ["Win32", false],
    ["Linux x86_64", false],
  ])("reads %s as Mac: %s", (platform, mac) => {
    vi.spyOn(navigator, "platform", "get").mockReturnValue(platform);

    expect(isMacPlatform()).toBe(mac);
  });

  it("falls back to the user agent when the platform is blank", () => {
    vi.spyOn(navigator, "platform", "get").mockReturnValue("");
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)",
    );

    expect(isMacPlatform()).toBe(true);
  });

  it("writes the undo chord for each platform", () => {
    expect(undoShortcutLabel(true)).toBe("⌘Z");
    expect(undoShortcutLabel(false)).toBe("Ctrl+Z");
    expect(undoAriaKeyshortcuts(true)).toBe("Meta+Z");
    expect(undoAriaKeyshortcuts(false)).toBe("Control+Z");
  });
});
