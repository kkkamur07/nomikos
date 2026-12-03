import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../../api/client";
import { useEditorSelection } from "./useEditorSelection";

type Input = Parameters<typeof useEditorSelection>[0];

const PENTAGON: [number, number][] = [
  [0, 0],
  [10, 0],
  [20, 0],
  [20, 10],
  [0, 10],
];

function setup() {
  const updateSegmentPoints = vi.fn(() => Promise.resolve());
  const setLineError = vi.fn();
  const pairing = {
    selectedSegmentId: "a",
    setSelectedSegmentId: vi.fn(),
    setSelectedSegmentIds: vi.fn(),
    setApprovedTextDraft: vi.fn(),
  } as unknown as Input["pairing"];
  const mutations = {
    selectedLineId: null,
    setSelectedLineId: vi.fn(),
    updateSegmentPoints,
  } as unknown as Input["mutations"];
  const view = renderHook(() =>
    useEditorSelection({
      lines: [{ id: "a", points: PENTAGON } as unknown as LineResponse],
      layoutLines: [],
      pairing,
      mutations,
      setStripDismissed: vi.fn(),
      setSelectedRegionId: vi.fn(),
      resetTools: vi.fn(),
      setLineError,
    }),
  );
  return { ...view, updateSegmentPoints, setLineError };
}

describe("useEditorSelection box-selected vertices", () => {
  it("removes them all in one geometry update", () => {
    const view = setup();
    act(() => view.result.current.selectVertices([1, 2]));
    expect(view.result.current.selectedVertexIndices).toEqual([1, 2]);

    act(() => view.result.current.removeSelectedVertices());

    expect(view.updateSegmentPoints).toHaveBeenCalledTimes(1);
    expect(view.updateSegmentPoints).toHaveBeenCalledWith("a", [
      [0, 0],
      [20, 10],
      [0, 10],
    ]);
    expect(view.result.current.selectedVertexIndices).toEqual([]);
  });

  it("keeps the polygon when fewer than three vertices would remain", () => {
    const view = setup();
    act(() => view.result.current.selectVertices([0, 1, 2]));

    act(() => view.result.current.removeSelectedVertices());

    expect(view.updateSegmentPoints).not.toHaveBeenCalled();
    expect(view.setLineError).toHaveBeenCalledWith(
      "A segment needs at least 3 points.",
    );
  });

  // Rewritten: a single click used to empty the box's picks (one selected
  // vertex was separate state); now it replaces them with that vertex.
  it("clicking one vertex replaces the picked vertices with it", () => {
    const view = setup();
    act(() => view.result.current.selectVertices([1, 2]));
    act(() => view.result.current.selectVertex(3));

    expect(view.result.current.selectedVertexIndices).toEqual([3]);
  });
});
