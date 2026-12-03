import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { isMacPlatform, primaryChord } from "./editorShortcutCatalog";

export type ContextMenuItem =
  | {
      id: string;
      label: string;
      shortcutId?: string;
      disabled?: boolean;
      onSelect: () => void;
    }
  | { id: string; separator: true };

/** Shift a menu left and up until it sits inside the viewport, never negative. */
export function clampMenuPosition(
  x: number,
  y: number,
  width: number,
  height: number,
  viewportWidth: number,
  viewportHeight: number,
  margin = 4,
): { left: number; top: number } {
  const left = Math.max(margin, Math.min(x, viewportWidth - width - margin));
  const top = Math.max(margin, Math.min(y, viewportHeight - height - margin));
  return { left, top };
}

type PageEditorMenuHandlers = {
  merge: () => void;
  split: () => void;
  delete: () => void;
  tag: () => void;
  approve: () => void;
  editPoints: () => void;
  doneEditingPoints: () => void;
};

/**
 * The segment actions, enabled by what is selected and which level is open.
 * Split arms the Cut tool on the box; it does not cut at the pointer. Tag and
 * Approve act on one box, and only while the page can (``canTag``,
 * ``canApprove``). ``canDelete`` defaults to "anything selected".
 */
export function pageEditorMenuItems(args: {
  selectionCount: number;
  level: "page" | "points";
  canSplit: boolean;
  canMerge: boolean;
  canDelete?: boolean;
  canTag?: boolean;
  canApprove?: boolean;
  handlers: PageEditorMenuHandlers;
}): ContextMenuItem[] {
  const { selectionCount, level, canSplit, canMerge, handlers } = args;
  const one = selectionCount === 1;
  const canDelete = args.canDelete ?? selectionCount >= 1;
  const items: ContextMenuItem[] = [
    {
      id: "merge",
      label: "Merge",
      shortcutId: "tool-merge",
      disabled: !(selectionCount >= 2 && canMerge),
      onSelect: handlers.merge,
    },
    {
      id: "split",
      label: "Split",
      shortcutId: "tool-cut",
      disabled: !(one && canSplit),
      onSelect: handlers.split,
    },
    {
      id: "delete",
      label: "Delete",
      shortcutId: "delete",
      disabled: !canDelete,
      onSelect: handlers.delete,
    },
    // No chord: Cmd/Ctrl+K tags a text span, not the box.
    {
      id: "tag",
      label: "Tag…",
      disabled: !(one && (args.canTag ?? true)),
      onSelect: handlers.tag,
    },
    {
      id: "approve",
      label: "Approve",
      shortcutId: "approve-next",
      disabled: !(one && (args.canApprove ?? true)),
      onSelect: handlers.approve,
    },
    { id: "separator-points", separator: true },
  ];
  if (level === "page") {
    items.push({
      id: "edit-points",
      label: "Edit points",
      shortcutId: "edit-points",
      disabled: selectionCount !== 1,
      onSelect: handlers.editPoints,
    });
  } else {
    items.push({
      id: "done-editing-points",
      label: "Done editing points",
      shortcutId: "exit-points",
      onSelect: handlers.doneEditingPoints,
    });
  }
  return items;
}

export function PageEditorContextMenu({
  x,
  y,
  items,
  onClose,
  isMac = isMacPlatform(),
}: {
  x: number;
  y: number;
  items: ContextMenuItem[];
  onClose: () => void;
  isMac?: boolean;
}) {
  const menuRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState({ left: x, top: y });
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useLayoutEffect(() => {
    const menu = menuRef.current;
    if (!menu) return;
    const rect = menu.getBoundingClientRect();
    setPosition(
      clampMenuPosition(
        x,
        y,
        rect.width,
        rect.height,
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }, [x, y, items]);

  useEffect(() => {
    if (menuRef.current) enabledButtons(menuRef.current)[0]?.focus();
  }, []);

  useEffect(() => {
    const close = () => onCloseRef.current();
    const onPointerDown = (event: PointerEvent) => {
      if (!menuRef.current?.contains(event.target as Node)) close();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("scroll", close, true);
    window.addEventListener("blur", close);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("blur", close);
      window.removeEventListener("resize", close);
    };
  }, []);

  const select = (item: Extract<ContextMenuItem, { label: string }>) => {
    if (item.disabled) return;
    item.onSelect();
    onClose();
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const menu = menuRef.current;
    if (!menu) return;
    const enabled = enabledButtons(menu);
    const index = enabled.indexOf(document.activeElement as HTMLButtonElement);
    let next: number | null = null;
    switch (event.key) {
      case "ArrowDown":
        next = index < 0 ? 0 : (index + 1) % enabled.length;
        break;
      case "ArrowUp":
        next =
          index < 0
            ? enabled.length - 1
            : (index - 1 + enabled.length) % enabled.length;
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = enabled.length - 1;
        break;
      case "Escape":
        event.preventDefault();
        event.stopPropagation();
        onClose();
        return;
      case "Enter":
      case " ":
        event.preventDefault();
        event.stopPropagation();
        if (index >= 0) enabled[index].click();
        return;
      default:
        return;
    }
    // Keys the menu handled stay in the menu: arrows must not nudge the
    // selection behind it.
    event.preventDefault();
    event.stopPropagation();
    enabled[next]?.focus();
  };

  return (
    <div
      ref={menuRef}
      className="pe-ctx"
      role="menu"
      aria-label="Segment actions"
      style={{ position: "fixed", left: position.left, top: position.top }}
      onKeyDown={onKeyDown}
      onContextMenu={(event) => event.preventDefault()}
    >
      {items.map((item) =>
        "separator" in item ? (
          <div key={item.id} className="pe-ctx__sep" role="separator" />
        ) : (
          <button
            key={item.id}
            type="button"
            role="menuitem"
            className="pe-ctx__item"
            disabled={item.disabled}
            aria-disabled={item.disabled ? "true" : undefined}
            onClick={() => select(item)}
          >
            <span>{item.label}</span>
            {item.shortcutId ? (
              <span className="pe-ctx__key" aria-hidden="true">
                {primaryChord(item.shortcutId, isMac)}
              </span>
            ) : null}
          </button>
        ),
      )}
    </div>
  );
}

function enabledButtons(menu: HTMLElement): HTMLButtonElement[] {
  return Array.from(
    menu.querySelectorAll<HTMLButtonElement>('button[role="menuitem"]'),
  ).filter((button) => !button.disabled);
}
