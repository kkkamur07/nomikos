export const PAGE_EDITOR_SHORTCUTS = {
  SELECT: "V",
  RECTANGLE: "B",
  POLYGON: "P",
  REGION: "G",
  TRANSCRIPT: "T",
  DELETE: "⌫",
  MERGE: "M",
  /** X still arms it too, from before C did. */
  CUT: "C",
  /** Split the line at the caret, in the strip or a transcript row. */
  SPLIT: "⇧⌘↵",
} as const;

/** The same chord in ``aria-keyshortcuts`` syntax, both platforms. */
export const SPLIT_ARIA_KEYSHORTCUTS = "Shift+Meta+Enter Shift+Control+Enter";

/** Cmd/Ctrl+Shift+Enter, the split chord. */
export function isSplitChord(event: {
  key: string;
  shiftKey: boolean;
  metaKey: boolean;
  ctrlKey: boolean;
}): boolean {
  return (
    event.key === "Enter" && event.shiftKey && (event.metaKey || event.ctrlKey)
  );
}

/** A caret at either end, or a selection range, cuts nothing. */
export function caretSplitsText(
  text: string,
  selectionStart: number,
  selectionEnd: number,
): boolean {
  return (
    selectionStart === selectionEnd &&
    selectionStart > 0 &&
    selectionStart < text.length
  );
}
