import { fireEvent, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { useEditorShortcuts } from "./useEditorShortcuts";

type Input = Parameters<typeof useEditorShortcuts>[0];

function input(overrides: Partial<Input> = {}): Input {
  return {
    selectedSegmentId: null,
    selectedLineId: null,
    selectedVertexIndex: null,
    selectedVertexCount: 0,
    segmentGroupSize: 0,
    onPickDrawMode: vi.fn(),
    canCut: false,
    onRemoveSelectedVertex: vi.fn(),
    onRemoveSelectedVertices: vi.fn(),
    onDeleteSelection: vi.fn(),
    onDeleteGroup: vi.fn(),
    onEscape: vi.fn(),
    onMerge: undefined,
    onUndo: vi.fn(),
    onRedo: vi.fn(),
    canCompletePolygon: false,
    onCompletePolygon: vi.fn(),
    onPreviousPage: undefined,
    onNextPage: undefined,
    ...overrides,
  };
}

function pressDelete(key = "Delete") {
  fireEvent.keyDown(window, { key });
}

describe("useEditorShortcuts Delete", () => {
  it("deletes a group of two or more in one go, not the anchor alone", () => {
    const handlers = input({ selectedSegmentId: "a", segmentGroupSize: 2 });
    renderHook(() => useEditorShortcuts(handlers));

    pressDelete("Backspace");

    expect(handlers.onDeleteGroup).toHaveBeenCalledTimes(1);
    expect(handlers.onDeleteSelection).not.toHaveBeenCalled();
  });

  it("removes box-selected vertices before the segment", () => {
    const handlers = input({ selectedSegmentId: "a", selectedVertexCount: 3 });
    renderHook(() => useEditorShortcuts(handlers));

    pressDelete();

    expect(handlers.onRemoveSelectedVertices).toHaveBeenCalledTimes(1);
    expect(handlers.onDeleteSelection).not.toHaveBeenCalled();
  });

  it("keeps the single vertex and single segment paths", () => {
    const vertex = input({ selectedSegmentId: "a", selectedVertexIndex: 1 });
    const first = renderHook(() => useEditorShortcuts(vertex));
    pressDelete();
    expect(vertex.onRemoveSelectedVertex).toHaveBeenCalledTimes(1);
    first.unmount();

    const single = input({ selectedSegmentId: "a" });
    renderHook(() => useEditorShortcuts(single));
    pressDelete();
    expect(single.onDeleteSelection).toHaveBeenCalledTimes(1);
    expect(single.onDeleteGroup).not.toHaveBeenCalled();
  });
});

describe("useEditorShortcuts X", () => {
  it("arms the Cut tool only while one segment can be cut", () => {
    const idle = input();
    const first = renderHook(() => useEditorShortcuts(idle));
    fireEvent.keyDown(window, { key: "x" });
    expect(idle.onPickDrawMode).not.toHaveBeenCalled();
    first.unmount();

    const ready = input({ selectedSegmentId: "a", canCut: true });
    renderHook(() => useEditorShortcuts(ready));
    fireEvent.keyDown(window, { key: "X" });
    expect(ready.onPickDrawMode).toHaveBeenCalledWith("cut");
    fireEvent.keyDown(window, { key: "x", metaKey: true });
    expect(ready.onPickDrawMode).toHaveBeenCalledTimes(1);
  });
});
