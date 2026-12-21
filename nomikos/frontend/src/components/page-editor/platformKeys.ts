/**
 * Whether shortcuts should be written the Mac way (⌘) or with Ctrl. Read from
 * the browser each time, and false where there is no navigator (server render,
 * some tests), so a label is never wrong for long and never throws.
 */
export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  const platform =
    (navigator as Navigator & { userAgentData?: { platform?: string } })
      .userAgentData?.platform ??
    navigator.platform ??
    "";
  if (platform) return /mac|iphone|ipad|ipod/i.test(platform);
  return /mac os x|macintosh|iphone|ipad/i.test(navigator.userAgent ?? "");
}

/** The undo chord as the researcher presses it: "⌘Z" or "Ctrl+Z". */
export function undoShortcutLabel(mac: boolean = isMacPlatform()): string {
  return mac ? "⌘Z" : "Ctrl+Z";
}

/** The same chord in ``aria-keyshortcuts`` syntax. */
export function undoAriaKeyshortcuts(mac: boolean = isMacPlatform()): string {
  return mac ? "Meta+Z" : "Control+Z";
}

/** The redo chord as the researcher presses it: "⌘⇧Z" or "Ctrl+Shift+Z". */
export function redoShortcutLabel(mac: boolean = isMacPlatform()): string {
  return mac ? "⌘⇧Z" : "Ctrl+Shift+Z";
}

/** Redo chords in ``aria-keyshortcuts`` syntax. */
export function redoAriaKeyshortcuts(mac: boolean = isMacPlatform()): string {
  return mac ? "Meta+Shift+Z" : "Control+Shift+Z Control+Y";
}
