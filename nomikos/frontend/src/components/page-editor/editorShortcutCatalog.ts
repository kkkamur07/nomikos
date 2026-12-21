/**
 * Every key and gesture the page editor answers to, in one list.
 *
 * The hover hints on the tool buttons, the right-click menu and the ``?``
 * sheet all read from here, so a key named in one place is the key named in
 * the other two. This file only describes keys: binding them is the shortcut
 * hooks' job.
 *
 * A chord is a list of tokens. ``Mod`` is Cmd on macOS and Ctrl elsewhere;
 * mouse gestures (``Click``, ``Drag``) are tokens like any key, so "Shift
 * click" is ``["Shift", "Click"]``.
 */

export type ShortcutGroup =
  "selection" | "levels" | "actions" | "tools" | "text" | "navigation";

export type ShortcutEntry = {
  id: string;
  label: string;
  /** Alternatives; each one a chord of tokens pressed together. */
  keys: string[][];
  group: ShortcutGroup;
};

export const SHORTCUT_GROUPS: {
  id: ShortcutGroup;
  title: string;
  note?: string;
}[] = [
  { id: "selection", title: "Selection", note: "The same at both levels." },
  {
    id: "levels",
    title: "Levels",
    note: "The page level picks boxes.",
  },
  { id: "actions", title: "Actions" },
  { id: "tools", title: "Tools" },
  { id: "text", title: "Text" },
  { id: "navigation", title: "Navigation" },
];

export const EDITOR_SHORTCUTS: readonly ShortcutEntry[] = [
  { id: "select", label: "Select", keys: [["Click"]], group: "selection" },
  {
    id: "select-toggle",
    label: "Add or remove",
    keys: [
      ["Shift", "Click"],
      ["Mod", "Click"],
    ],
    group: "selection",
  },
  {
    id: "select-inside",
    label: "Select inside a rectangle",
    keys: [["Shift", "Drag"]],
    group: "selection",
  },
  {
    id: "select-all",
    label: "Select all",
    keys: [["Mod", "A"]],
    group: "selection",
  },
  {
    id: "select-clear",
    label: "Clear or step out",
    keys: [["Esc"]],
    group: "selection",
  },
  {
    id: "edit-points",
    label: "Edit points",
    keys: [["Double-click"]],
    group: "levels",
  },
  {
    id: "exit-points",
    label: "Done editing points",
    keys: [["Esc"]],
    group: "levels",
  },
  {
    id: "move",
    label: "Move selected",
    keys: [["Drag a selected item"]],
    group: "actions",
  },
  { id: "nudge", label: "Nudge", keys: [["Arrows"]], group: "actions" },
  {
    id: "nudge-more",
    label: "Nudge more",
    keys: [["Shift", "Arrows"]],
    group: "actions",
  },
  {
    id: "delete",
    label: "Delete",
    keys: [["Backspace"], ["Delete"]],
    group: "actions",
  },
  { id: "undo", label: "Undo", keys: [["Mod", "Z"]], group: "actions" },
  {
    id: "redo",
    label: "Redo",
    keys: [["Mod", "Shift", "Z"]],
    group: "actions",
  },
  { id: "tool-select", label: "Select", keys: [["V"]], group: "tools" },
  { id: "tool-box", label: "Box", keys: [["B"]], group: "tools" },
  { id: "tool-polygon", label: "Polygon", keys: [["P"]], group: "tools" },
  { id: "tool-region", label: "Region", keys: [["G"]], group: "tools" },
  { id: "tool-cut", label: "Cut", keys: [["C"], ["X"]], group: "tools" },
  {
    id: "tool-merge",
    label: "Merge",
    keys: [["M"], ["Mod", "J"]],
    group: "tools",
  },
  {
    id: "transcript",
    label: "Transcript pane",
    keys: [["T"]],
    group: "tools",
  },
  {
    id: "split",
    label: "Split at cursor",
    keys: [["Mod", "Shift", "Enter"]],
    group: "text",
  },
  {
    id: "join",
    label: "Join with line above (at line start)",
    keys: [["Backspace"]],
    group: "text",
  },
  {
    id: "approve-next",
    label: "Approve and next",
    keys: [["Mod", "Enter"]],
    group: "text",
  },
  {
    id: "tag",
    label: "Tag selected text",
    keys: [["Mod", "K"]],
    group: "text",
  },
  {
    id: "pan",
    label: "Pan",
    keys: [["Drag"], ["Space", "Drag"]],
    group: "navigation",
  },
  {
    id: "page-prev",
    label: "Previous page",
    keys: [["PageUp"]],
    group: "navigation",
  },
  {
    id: "page-next",
    label: "Next page",
    keys: [["PageDown"]],
    group: "navigation",
  },
  {
    id: "sheet",
    label: "This sheet",
    keys: [["?"]],
    group: "navigation",
  },
];

const BY_ID = new Map(EDITOR_SHORTCUTS.map((entry) => [entry.id, entry]));

/** The entry for an id; throws on a typo so a stale id fails a test. */
export function shortcut(id: string): ShortcutEntry {
  const entry = BY_ID.get(id);
  if (!entry) throw new Error(`Unknown editor shortcut: ${id}`);
  return entry;
}

const MODIFIERS = new Set(["Mod", "Shift", "Alt"]);

const MAC_TOKENS: Record<string, string> = {
  Mod: "⌘",
  Shift: "⇧",
  Alt: "⌥",
  Enter: "↵",
  Backspace: "⌫",
  Delete: "⌦",
};

const OTHER_TOKENS: Record<string, string> = {
  Mod: "Ctrl",
  Alt: "Alt",
};

const SHARED_TOKENS: Record<string, string> = {
  Arrows: "↑↓←→",
  PageUp: "PgUp",
  PageDown: "PgDn",
};

function tokenText(token: string, isMac: boolean): string {
  const own = isMac ? MAC_TOKENS[token] : OTHER_TOKENS[token];
  return own ?? SHARED_TOKENS[token] ?? token;
}

/**
 * One chord as the person reads it: ``⌘⇧Z`` on macOS, ``Ctrl+Shift+Z``
 * elsewhere. On macOS a modifier glyph runs straight into what follows, as
 * the system menus print it; everything else is joined with ``+``.
 */
export function formatChord(chord: string[], isMac: boolean): string {
  let text = "";
  chord.forEach((token, index) => {
    if (index > 0) {
      const glued = isMac && MODIFIERS.has(chord[index - 1]);
      text += glued ? "" : "+";
    }
    text += tokenText(token, isMac);
  });
  return text;
}

type PlatformNavigator = {
  platform?: string;
  userAgent?: string;
  userAgentData?: { platform?: string };
};

/** True on macOS and iOS, where Cmd stands in for Ctrl. */
export function isMacPlatform(
  nav: PlatformNavigator | undefined = typeof navigator === "undefined"
    ? undefined
    : (navigator as PlatformNavigator),
): boolean {
  const platform = nav?.userAgentData?.platform || nav?.platform || "";
  if (platform) return /mac|iphone|ipad|ipod/i.test(platform);
  return /mac os x|macintosh|iphone|ipad/i.test(nav?.userAgent ?? "");
}

/** The first chord of an entry, formatted; the one a hint has room for. */
export function primaryChord(id: string, isMac: boolean): string {
  const [first] = shortcut(id).keys;
  return first ? formatChord(first, isMac) : "";
}

/** A hover hint such as "Cut (C)". */
export function shortcutHint(
  id: string,
  isMac: boolean,
  label = shortcut(id).label,
): string {
  const chord = primaryChord(id, isMac);
  return chord ? `${label} (${chord})` : label;
}

const MOUSE_TOKENS = new Set(["Click", "Double-click", "Drag", "Arrows"]);

const ARIA_TOKENS: Record<string, string> = { Esc: "Escape" };

/**
 * The entry's keyboard chords in ``aria-keyshortcuts`` syntax, both
 * platforms; gestures that need the mouse have no ARIA spelling and are left
 * out.
 */
export function ariaKeyShortcuts(id: string): string {
  const chords: string[] = [];
  for (const chord of shortcut(id).keys) {
    if (chord.some((token) => MOUSE_TOKENS.has(token))) continue;
    const spell = (mod: string) =>
      chord
        .map((token) => (token === "Mod" ? mod : (ARIA_TOKENS[token] ?? token)))
        .join("+");
    if (chord.includes("Mod")) chords.push(spell("Meta"), spell("Control"));
    else chords.push(spell(""));
  }
  return chords.join(" ");
}
