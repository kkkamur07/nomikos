import { fireEvent, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { useEditorShortcuts } from "./useEditorShortcuts";

type Input = Parameters<typeof useEditorShortcuts>[0];

function input(overrides: Partial<Input> = {}): Input {
  return {
    selectedSegmentId: null,
    selectedLineId: null,
    pointLevel: false,
    selectedVertexCount: 0,
    segmentGroupSize: 0,
    onPickDrawMode: vi.fn(),
    onSelectTool: vi.fn(),
    canCut: false,
    onRemoveSelectedVertices: vi.fn(),
    onDeleteSelection: vi.fn(),
    onDeleteGroup: vi.fn(),
    onEscape: vi.fn(),
    onMerge: undefined,
    onSelectAll: vi.fn(),
    canNudge: false,
    onNudge: vi.fn(),
    getZoomLevel: () => 1,
    onUndo: vi.fn(),
    onRedo: vi.fn(),
    canCompletePolygon: false,
    onCompletePolygon: vi.fn(),
    onPreviousPage: undefined,
    onNextPage: undefined,
    ...overrides,
  };
}

function press(key: string, init: Partial<KeyboardEventInit> = {}) {
  fireEvent.keyDown(window, { key, ...init });
}

describe("useEditorShortcuts Delete", () => {
  it("deletes a group of two or more in one go, not the anchor alone", () => {
    const handlers = input({ selectedSegmentId: "a", segmentGroupSize: 2 });
    renderHook(() => useEditorShortcuts(handlers));

    press("Backspace");

    expect(handlers.onDeleteGroup).toHaveBeenCalledTimes(1);
    expect(handlers.onDeleteSelection).not.toHaveBeenCalled();
  });

  // Rewritten: picked vertices used to win whenever the segment had any; now
  // Delete removes them at point level only.
  it("at point level removes the picked vertices, never the segment", () => {
    const handlers = input({
      selectedSegmentId: "a",
      pointLevel: true,
      selectedVertexCount: 3,
    });
    const first = renderHook(() => useEditorShortcuts(handlers));
    press("Delete");
    expect(handlers.onRemoveSelectedVertices).toHaveBeenCalledTimes(1);
    expect(handlers.onDeleteSelection).not.toHaveBeenCalled();
    first.unmount();

    const none = input({ selectedSegmentId: "a", pointLevel: true });
    renderHook(() => useEditorShortcuts(none));
    press("Delete");
    expect(none.onDeleteSelection).not.toHaveBeenCalled();
    expect(none.onRemoveSelectedVertices).not.toHaveBeenCalled();
  });

  // Rewritten: the single selected vertex path is gone (one vertex is a
  // selection of one); the single segment path stays.
  it("at page level deletes the selected segment", () => {
    const single = input({ selectedSegmentId: "a" });
    renderHook(() => useEditorShortcuts(single));
    press("Delete");
    expect(single.onDeleteSelection).toHaveBeenCalledTimes(1);
    expect(single.onDeleteGroup).not.toHaveBeenCalled();
  });
});

// Rewritten: was "useEditorShortcuts X" with X the only Cut key.
describe("useEditorShortcuts tools", () => {
  it("C arms the Cut tool, X too, only while one segment can be cut", () => {
    const idle = input();
    const first = renderHook(() => useEditorShortcuts(idle));
    press("c");
    expect(idle.onPickDrawMode).not.toHaveBeenCalled();
    first.unmount();

    const ready = input({ selectedSegmentId: "a", canCut: true });
    renderHook(() => useEditorShortcuts(ready));
    press("C");
    press("x");
    expect(ready.onPickDrawMode).toHaveBeenNthCalledWith(1, "cut");
    expect(ready.onPickDrawMode).toHaveBeenNthCalledWith(2, "cut");
    press("c", { metaKey: true });
    press("x", { ctrlKey: true });
    expect(ready.onPickDrawMode).toHaveBeenCalledTimes(2);
  });

  it("V is the Select tool", () => {
    const handlers = input();
    renderHook(() => useEditorShortcuts(handlers));
    press("v");
    expect(handlers.onSelectTool).toHaveBeenCalledTimes(1);
  });

  it("M and Cmd/Ctrl+J merge, Cmd+M does not", () => {
    const onMerge = vi.fn();
    renderHook(() => useEditorShortcuts(input({ onMerge })));
    press("m");
    press("j", { metaKey: true });
    press("j", { ctrlKey: true });
    press("m", { metaKey: true });
    press("j");
    expect(onMerge).toHaveBeenCalledTimes(3);
  });

  it("Cmd/Ctrl+A selects all and keeps the browser from selecting the page", () => {
    const handlers = input();
    renderHook(() => useEditorShortcuts(handlers));
    const event = new KeyboardEvent("keydown", {
      key: "a",
      metaKey: true,
      cancelable: true,
    });
    window.dispatchEvent(event);
    press("a");
    expect(handlers.onSelectAll).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
  });

  it("Esc goes to the escape handler", () => {
    const handlers = input();
    renderHook(() => useEditorShortcuts(handlers));
    press("Escape");
    expect(handlers.onEscape).toHaveBeenCalledTimes(1);
  });
});

describe("useEditorShortcuts arrows", () => {
  it("nudge 2 screen px, Shift ten times, scaled by the zoom", () => {
    const handlers = input({ canNudge: true, getZoomLevel: () => 2 });
    renderHook(() => useEditorShortcuts(handlers));
    press("ArrowRight");
    press("ArrowUp", { shiftKey: true });
    expect(handlers.onNudge).toHaveBeenNthCalledWith(1, [1, 0]);
    expect(handlers.onNudge).toHaveBeenNthCalledWith(2, [0, -10]);
  });

  it("leave the arrows alone with nothing to move", () => {
    const handlers = input();
    renderHook(() => useEditorShortcuts(handlers));
    const event = new KeyboardEvent("keydown", {
      key: "ArrowDown",
      cancelable: true,
    });
    window.dispatchEvent(event);
    expect(handlers.onNudge).not.toHaveBeenCalled();
    expect(event.defaultPrevented).toBe(false);
  });
});
