import { useEffect, useRef } from "react";

import {
  lineTextHasNothingToRedo,
  lineTextHasNoTypingToUndo,
} from "../components/page-editor/lineTextUndo";

interface ShortcutHandlers {
  onDrawBox?: () => void;
  onDrawPolygon?: () => void;
  onSelectTool?: () => void;
  onCut?: () => void;
  onMerge?: () => void;
  onSelectAll?: () => void;
  /** Arrow keys, with the key pressed and whether Shift was held. */
  onNudge?: (key: string, shift: boolean) => void;
  onDelete?: () => void;
  onEscape?: () => void;
  onEnter?: () => void;
  onUndo?: () => void;
  onRedo?: () => void;
  onPreviousPage?: () => void;
  onNextPage?: () => void;
}

type Shortcut = {
  handler: keyof ShortcutHandlers;
  matches: (key: string, ctrl: boolean, shift: boolean) => boolean;
  /** Enter keeps its default so a focused button still activates. */
  keepDefault?: boolean;
};

/**
 * First match wins, in this order. PageUp/PageDown mean previous/next page of
 * the document: nothing in the editor scrolls with these keys.
 */
const SHORTCUTS: readonly Shortcut[] = [
  {
    handler: "onPreviousPage",
    matches: (key, ctrl) => key === "pageup" && !ctrl,
  },
  {
    handler: "onNextPage",
    matches: (key, ctrl) => key === "pagedown" && !ctrl,
  },
  { handler: "onDrawBox", matches: (key, ctrl) => key === "b" && !ctrl },
  { handler: "onDrawPolygon", matches: (key, ctrl) => key === "p" && !ctrl },
  { handler: "onSelectTool", matches: (key, ctrl) => key === "v" && !ctrl },
  // C arms the Cut tool; X still does, from before C did. Cmd/Ctrl+C and
  // Cmd/Ctrl+X stay the browser's.
  {
    handler: "onCut",
    matches: (key, ctrl) => (key === "c" || key === "x") && !ctrl,
  },
  // M or Cmd/Ctrl+J merges the selected segments. Never Cmd+M: on a Mac that
  // minimises the window.
  {
    handler: "onMerge",
    matches: (key, ctrl) => (key === "m" && !ctrl) || (key === "j" && ctrl),
  },
  { handler: "onSelectAll", matches: (key, ctrl) => key === "a" && ctrl },
  {
    handler: "onNudge",
    matches: (key, ctrl) =>
      !ctrl &&
      (key === "arrowleft" ||
        key === "arrowright" ||
        key === "arrowup" ||
        key === "arrowdown"),
  },
  {
    handler: "onDelete",
    matches: (key, ctrl) => (key === "delete" || key === "backspace") && !ctrl,
  },
  { handler: "onEscape", matches: (key) => key === "escape" },
  { handler: "onEnter", matches: (key) => key === "enter", keepDefault: true },
  {
    handler: "onUndo",
    matches: (key, ctrl, shift) => ctrl && key === "z" && !shift,
  },
  {
    handler: "onRedo",
    matches: (key, ctrl, shift) =>
      (ctrl && shift && key === "z") || (ctrl && !shift && key === "y"),
  },
];

/**
 * Resolve the pressed key across Windows, Linux, macOS, and non-Latin keyboard
 * layouts (Greek, Syriac, Hebrew, Arabic, Cyrillic, etc.).
 *
 * ASCII letters use ``e.key`` so QWERTZ/AZERTY layouts follow their printed
 * keycaps. When a non-Latin layout produces a non-ASCII glyph (e.g. ``ζ`` for
 * physical Z), fall back to ``e.code`` (``KeyZ`` -> ``"z"``) so Ctrl+Z / Cmd+Z
 * and Redo keep working while transcribing.
 */
export function normalizedShortcutKey(e: KeyboardEvent): string {
  const key = e.key.toLowerCase();
  if (/^[a-z]$/.test(key)) return key;
  if (e.code && /^Key[A-Z]$/.test(e.code)) {
    return e.code.slice(3).toLowerCase();
  }
  return key;
}

/**
 * A focused control that takes keyboard input keeps its keys: Backspace in a
 * select, type-ahead letters in a listbox, Delete in a contenteditable.
 */
function ownsKeyboard(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.closest('[contenteditable]:not([contenteditable="false"])'))
    return true;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  const role = target.getAttribute("role");
  return role === "listbox" || role === "option" || role === "combobox";
}

/**
 * Undo reaches the page from a line's text box once the box has no typing of
 * its own to undo, Redo once it also has no text redo (see lineTextUndo).
 * Every other key stays the box's.
 */
function passesThroughTextBox(
  target: EventTarget | null,
  handler: keyof ShortcutHandlers,
): boolean {
  if (handler !== "onUndo" && handler !== "onRedo") return false;
  // Non-text form controls (select dropdowns, checkboxes, radio/range/button
  // inputs) have no browser text undo stack, so Cmd/Ctrl+Z and Redo always
  // reach the page editor instead of being swallowed.
  if (target instanceof HTMLSelectElement) return true;
  if (
    target instanceof HTMLInputElement &&
    [
      "checkbox",
      "radio",
      "button",
      "submit",
      "reset",
      "range",
      "color",
    ].includes(target.type)
  ) {
    return true;
  }
  if (handler === "onUndo") return lineTextHasNoTypingToUndo(target);
  return lineTextHasNothingToRedo(target);
}

/**
 * Arrow keys move focus inside a toolbar, menu, tab list or slider. Those
 * keep them, as does any handler that already took the key, so a nudge never
 * moves the selection while the researcher is walking a toolbar.
 */
function arrowsBelongElsewhere(event: KeyboardEvent): boolean {
  if (event.defaultPrevented) return true;
  const target = event.target;
  return (
    target instanceof Element &&
    target.closest(
      '[role="toolbar"], [role="menu"], [role="menubar"], [role="tablist"], [role="slider"], [role="radiogroup"], [role="grid"]',
    ) !== null
  );
}

export const useKeyboardShortcuts = (handlers: ShortcutHandlers) => {
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing) return;
      // Exclude Alt / AltGr (Windows/Linux reports AltGr as ctrlKey + altKey),
      // so typing AltGr characters never triggers Ctrl+Z / Ctrl+Y / etc.
      if (e.altKey) return;
      const key = normalizedShortcutKey(e);
      const ctrl = e.ctrlKey || e.metaKey;
      const shortcut = SHORTCUTS.find((entry) =>
        entry.matches(key, ctrl, e.shiftKey),
      );
      const handler = shortcut && handlersRef.current[shortcut.handler];
      if (!shortcut || !handler) return;
      if (
        ownsKeyboard(e.target) &&
        !passesThroughTextBox(e.target, shortcut.handler)
      ) {
        return;
      }
      if (shortcut.handler === "onNudge") {
        if (arrowsBelongElsewhere(e)) return;
        e.preventDefault();
        handlersRef.current.onNudge?.(e.key, e.shiftKey);
        return;
      }
      if (!shortcut.keepDefault) e.preventDefault();
      (handler as () => void)();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);
};
