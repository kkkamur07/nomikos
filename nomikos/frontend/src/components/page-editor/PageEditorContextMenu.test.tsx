import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import {
  clampMenuPosition,
  type ContextMenuItem,
  PageEditorContextMenu,
  pageEditorMenuItems,
} from "./PageEditorContextMenu";

function makeItems() {
  const a = vi.fn();
  const b = vi.fn();
  const c = vi.fn();
  const items: ContextMenuItem[] = [
    { id: "a", label: "Alpha", shortcutId: "tool-merge", onSelect: a },
    { id: "b", label: "Beta", disabled: true, onSelect: b },
    { id: "sep", separator: true },
    { id: "c", label: "Gamma", shortcutId: "tag", onSelect: c },
  ];
  return { items, a, b, c };
}

function renderMenu(isMac = true) {
  const { items, ...fns } = makeItems();
  const onClose = vi.fn();
  render(
    <PageEditorContextMenu
      x={10}
      y={20}
      items={items}
      onClose={onClose}
      isMac={isMac}
    />,
  );
  return { onClose, ...fns };
}

describe("PageEditorContextMenu", () => {
  it("shows chords from the catalogue", () => {
    renderMenu(true);
    expect(
      screen.getByRole("menuitem", { name: /Alpha/ }).textContent,
    ).toContain("M");
    expect(
      screen.getByRole("menuitem", { name: /Gamma/ }).textContent,
    ).toContain("⌘K");
  });

  it("uses Ctrl on other platforms", () => {
    renderMenu(false);
    expect(
      screen.getByRole("menuitem", { name: /Gamma/ }).textContent,
    ).toContain("Ctrl+K");
  });

  it("labels the menu and renders a separator", () => {
    renderMenu();
    expect(screen.getByRole("menu", { name: "Segment actions" })).toBeTruthy();
    expect(screen.getByRole("separator")).toBeTruthy();
  });

  it("focuses the first enabled item", () => {
    renderMenu();
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Alpha/ }),
    );
  });

  it("skips disabled items and wraps with the arrow keys", () => {
    renderMenu();
    const menu = screen.getByRole("menu");
    fireEvent.keyDown(menu, { key: "ArrowDown" });
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Gamma/ }),
    );
    fireEvent.keyDown(menu, { key: "ArrowDown" });
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Alpha/ }),
    );
    fireEvent.keyDown(menu, { key: "ArrowUp" });
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Gamma/ }),
    );
  });

  it("jumps with Home and End", () => {
    renderMenu();
    const menu = screen.getByRole("menu");
    fireEvent.keyDown(menu, { key: "End" });
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Gamma/ }),
    );
    fireEvent.keyDown(menu, { key: "Home" });
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: /Alpha/ }),
    );
  });

  it("activates with Enter and closes", () => {
    const { a, onClose } = renderMenu();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Enter" });
    expect(a).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("activates with Space", () => {
    const { a, onClose } = renderMenu();
    fireEvent.keyDown(screen.getByRole("menu"), { key: " " });
    expect(a).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("activates on click", () => {
    const { c, onClose } = renderMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: /Gamma/ }));
    expect(c).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("does nothing when a disabled item is clicked", () => {
    const { b, onClose } = renderMenu();
    const item = screen.getByRole("menuitem", { name: /Beta/ });
    expect(item.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(item);
    expect(b).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("closes on Escape", () => {
    const { onClose } = renderMenu();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("closes on a pointerdown outside but not inside", () => {
    const { onClose } = renderMenu();
    fireEvent.pointerDown(screen.getByRole("menu"));
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.pointerDown(document.body);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("closes on scroll, blur and resize", () => {
    const { onClose } = renderMenu();
    fireEvent.scroll(document.body);
    expect(onClose).toHaveBeenCalledTimes(1);
    fireEvent.blur(window);
    expect(onClose).toHaveBeenCalledTimes(2);
    fireEvent(window, new Event("resize"));
    expect(onClose).toHaveBeenCalledTimes(3);
  });
});

describe("clampMenuPosition", () => {
  it("leaves a menu that fits", () => {
    expect(clampMenuPosition(10, 20, 100, 50, 800, 600)).toEqual({
      left: 10,
      top: 20,
    });
  });

  it("shifts left when it overflows the right edge", () => {
    expect(clampMenuPosition(780, 20, 100, 50, 800, 600)).toEqual({
      left: 696,
      top: 20,
    });
  });

  it("shifts up when it overflows the bottom edge", () => {
    expect(clampMenuPosition(10, 590, 100, 50, 800, 600)).toEqual({
      left: 10,
      top: 546,
    });
  });

  it("falls back to the margin when larger than the viewport", () => {
    expect(clampMenuPosition(50, 50, 900, 700, 800, 600)).toEqual({
      left: 4,
      top: 4,
    });
  });
});

describe("pageEditorMenuItems", () => {
  const handlers = {
    merge: vi.fn(),
    split: vi.fn(),
    delete: vi.fn(),
    tag: vi.fn(),
    approve: vi.fn(),
    editPoints: vi.fn(),
    doneEditingPoints: vi.fn(),
  };

  function enabledIds(
    selectionCount: number,
    level: "page" | "points",
    canSplit = true,
    canMerge = true,
  ) {
    return pageEditorMenuItems({
      selectionCount,
      level,
      canSplit,
      canMerge,
      handlers,
    })
      .filter((item) => !("separator" in item) && !item.disabled)
      .map((item) => item.id);
  }

  it("enables nothing but points exit when empty", () => {
    expect(enabledIds(0, "page")).toEqual([]);
    expect(enabledIds(0, "points")).toEqual(["done-editing-points"]);
  });

  it("enables single-segment actions for one selection", () => {
    expect(enabledIds(1, "page")).toEqual([
      "split",
      "delete",
      "tag",
      "approve",
      "edit-points",
    ]);
    expect(enabledIds(1, "points")).toEqual([
      "split",
      "delete",
      "tag",
      "approve",
      "done-editing-points",
    ]);
  });

  it("enables merge for two or more selections", () => {
    expect(enabledIds(2, "page")).toEqual(["merge", "delete"]);
  });

  it("respects canDelete, canTag and canApprove", () => {
    const ids = pageEditorMenuItems({
      selectionCount: 1,
      level: "points",
      canSplit: true,
      canMerge: true,
      canDelete: false,
      canTag: false,
      canApprove: false,
      handlers,
    })
      .filter((item) => !("separator" in item) && !item.disabled)
      .map((item) => item.id);
    expect(ids).toEqual(["split", "done-editing-points"]);
  });

  it("respects canSplit and canMerge", () => {
    expect(enabledIds(1, "page", false)).not.toContain("split");
    expect(enabledIds(2, "page", true, false)).not.toContain("merge");
  });

  it("orders items, uses the ellipsis and wires shortcut ids", () => {
    const items = pageEditorMenuItems({
      selectionCount: 1,
      level: "page",
      canSplit: true,
      canMerge: true,
      handlers,
    });
    expect(items.map((item) => item.id)).toEqual([
      "merge",
      "split",
      "delete",
      "tag",
      "approve",
      "separator-points",
      "edit-points",
    ]);
    const tag = items[3];
    expect("label" in tag && tag.label).toBe("Tag…");
    expect("shortcutId" in tag && tag.shortcutId).toBeFalsy();
    const split = items[1];
    expect("label" in split && split.label).toBe("Split");
    expect("shortcutId" in split && split.shortcutId).toBe("tool-cut");
  });
});
