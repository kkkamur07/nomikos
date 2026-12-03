import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../../api/client";
import { useEditorSelection } from "./useEditorSelection";

type Input = Parameters<typeof useEditorSelection>[0];

const SQUARE: [number, number][] = [
  [0, 0],
  [10, 0],
  [10, 10],
  [0, 10],
];

function line(id: string, order: number): LineResponse {
  return { id, order, points: SQUARE } as unknown as LineResponse;
}

function setup({
  selectedSegmentId = "a" as string | null,
  selectedSegmentIds = [] as string[],
} = {}) {
  let current = { selectedSegmentId, selectedSegmentIds };
  const pairing = {
    get selectedSegmentId() {
      return current.selectedSegmentId;
    },
    get selectedSegmentIds() {
      return current.selectedSegmentIds;
    },
    setSelectedSegmentId: vi.fn(),
    setSelectedSegmentIds: vi.fn(),
    setApprovedTextDraft: vi.fn(),
    selectSegment: vi.fn(),
    addSegmentsToGroup: vi.fn(),
  };
  const mutations = {
    selectedLineId: null,
    setSelectedLineId: vi.fn(),
    setSaveMessage: vi.fn(),
    updateSegmentPoints: vi.fn(() => Promise.resolve()),
    moveSegments: vi.fn(() => Promise.resolve()),
  };
  const resetTools = vi.fn();
  const view = renderHook(() =>
    useEditorSelection({
      lines: [line("b", 1), line("a", 0)],
      layoutLines: [],
      pairing: pairing as unknown as Input["pairing"],
      mutations: mutations as unknown as Input["mutations"],
      setStripDismissed: vi.fn(),
      setSelectedRegionId: vi.fn(),
      resetTools,
    }),
  );
  // What a click on another box does to the pairing state, then a render.
  const select = (id: string) => {
    current = { selectedSegmentId: id, selectedSegmentIds: [] };
    view.rerender();
  };
  return { ...view, pairing, mutations, resetTools, select };
}

describe("useEditorSelection levels", () => {
  it("starts at page level and double-click enters point level", () => {
    const view = setup();
    expect(view.result.current.level).toBe("page");

    act(() => view.result.current.enterPointLevel("a"));

    expect(view.result.current.level).toBe("points");
    // Already the selected box: the selection is not touched.
    expect(view.pairing.selectSegment).not.toHaveBeenCalled();
  });

  it("entering for another box selects it alone", () => {
    const view = setup({ selectedSegmentId: "b" });

    act(() => view.result.current.enterPointLevel("a"));

    expect(view.pairing.selectSegment).toHaveBeenCalledWith("a", false);
  });

  it("Esc clears the picked points, then leaves point level, then clears", () => {
    const view = setup();
    act(() => view.result.current.enterPointLevel("a"));
    act(() => view.result.current.selectVertices([1, 2], false));

    act(() => view.result.current.escape());
    expect(view.result.current.selectedVertexIndices).toEqual([]);
    expect(view.result.current.level).toBe("points");

    act(() => view.result.current.escape());
    expect(view.result.current.level).toBe("page");
    expect(view.pairing.setSelectedSegmentId).not.toHaveBeenCalled();

    act(() => view.result.current.escape());
    expect(view.pairing.setSelectedSegmentId).toHaveBeenCalledWith(null);
    expect(view.pairing.setSelectedSegmentIds).toHaveBeenCalledWith([]);
  });

  it("Cmd+A picks every vertex at point level", () => {
    const view = setup();
    act(() => view.result.current.enterPointLevel("a"));

    act(() => view.result.current.selectAll());

    expect(view.result.current.selectedVertexIndices).toEqual([0, 1, 2, 3]);
  });

  it("Cmd+A picks every box, in reading order, at page level", () => {
    const view = setup();

    act(() => view.result.current.selectAll());

    expect(view.pairing.addSegmentsToGroup).toHaveBeenCalledWith(
      ["a", "b"],
      false,
    );
  });

  it("a rectangle replaces the boxes, Shift adds", () => {
    const view = setup();

    act(() => view.result.current.addSegmentsToGroup(["b"], false));
    act(() => view.result.current.addSegmentsToGroup(["b"], true));

    expect(view.pairing.addSegmentsToGroup).toHaveBeenNthCalledWith(
      1,
      ["b"],
      false,
    );
    expect(view.pairing.addSegmentsToGroup).toHaveBeenNthCalledWith(
      2,
      ["b"],
      true,
    );
  });

  it("vertex clicks replace and toggle; vertex boxes replace and add", () => {
    const view = setup();
    act(() => view.result.current.enterPointLevel("a"));

    act(() => view.result.current.selectVertex(1));
    act(() => view.result.current.selectVertex(2, true));
    expect(view.result.current.selectedVertexIndices).toEqual([1, 2]);
    act(() => view.result.current.selectVertex(1, true));
    expect(view.result.current.selectedVertexIndices).toEqual([2]);
    act(() => view.result.current.selectVertices([0, 3], true));
    expect(view.result.current.selectedVertexIndices).toEqual([2, 0, 3]);
    act(() => view.result.current.selectVertices([1], false));
    expect(view.result.current.selectedVertexIndices).toEqual([1]);
  });

  it("nudges the picked points at point level in one geometry write", () => {
    const view = setup();
    act(() => view.result.current.enterPointLevel("a"));
    act(() => view.result.current.selectVertices([1, 2], false));

    act(() => view.result.current.nudge([2, 0]));

    expect(view.mutations.updateSegmentPoints).toHaveBeenCalledWith("a", [
      [0, 0],
      [12, 0],
      [12, 10],
      [0, 10],
    ]);
    expect(view.mutations.moveSegments).not.toHaveBeenCalled();
  });

  it("nudges every selected box at page level", () => {
    const view = setup({
      selectedSegmentId: "a",
      selectedSegmentIds: ["a", "b"],
    });
    expect(view.result.current.canNudge).toBe(true);

    act(() => view.result.current.nudge([0, -20]));

    expect(view.mutations.moveSegments).toHaveBeenCalledWith(
      ["a", "b"],
      [0, -20],
    );
  });

  it("a group is never point level", () => {
    const view = setup({
      selectedSegmentId: "a",
      selectedSegmentIds: ["a", "b"],
    });

    act(() => view.result.current.enterPointLevel("a"));

    expect(view.pairing.selectSegment).toHaveBeenCalledWith("a", false);
  });

  it("double-click A, click B, click A: A is selected, not in point level", () => {
    const view = setup({ selectedSegmentId: "a" });
    act(() => view.result.current.enterPointLevel("a"));
    expect(view.result.current.level).toBe("points");

    act(() => view.select("b"));
    expect(view.result.current.level).toBe("page");
    act(() => view.select("a"));

    expect(view.result.current.level).toBe("page");
  });
});
