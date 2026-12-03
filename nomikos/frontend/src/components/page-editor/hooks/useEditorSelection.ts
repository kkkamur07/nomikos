import { useCallback, useEffect, useState } from "react";
import type { LayoutLineResponse, LineResponse } from "../../../api/client";
import { removePolygonVertex } from "../canvasGeometry";
import { withoutVertices } from "../segmentSelection";
import type { SetState } from "./editorHookTypes";
import type { useLayoutMutations } from "./useLayoutMutations";
import type { usePairingState } from "./usePairingState";

type EditorSelectionInput = {
  lines: LineResponse[];
  layoutLines: LayoutLineResponse[];
  pairing: ReturnType<typeof usePairingState>;
  mutations: ReturnType<typeof useLayoutMutations>;
  selectedVertexIndex: number | null;
  setSelectedVertexIndex: SetState<number | null>;
  setStripDismissed: SetState<boolean>;
  setSelectedRegionId: SetState<string | null>;
  /** Back to the Select tool, with no menu left open. */
  resetTools: () => void;
  /** Where a refused vertex removal says why. */
  setLineError?: SetState<string | null>;
};

/**
 * What a click, Esc or Delete does to the selection: one Segment (with
 * perhaps one of its vertices) or one baseline, never both.
 */
export function useEditorSelection({
  lines,
  layoutLines,
  pairing,
  mutations,
  selectedVertexIndex,
  setSelectedVertexIndex,
  setStripDismissed,
  setSelectedRegionId,
  resetTools,
  setLineError,
}: EditorSelectionInput) {
  const {
    selectedSegmentId,
    setSelectedSegmentId,
    setSelectedSegmentIds,
    setApprovedTextDraft,
  } = pairing;
  const { selectedLineId, setSelectedLineId } = mutations;
  const [vertexCommitSignal, setVertexCommitSignal] = useState(0);
  // Vertices picked by a box, beside the single selected vertex. Only ever
  // about the selected segment, so they go when it changes.
  const [selectedVertexIndices, setSelectedVertexIndices] = useState<number[]>(
    [],
  );
  useEffect(() => {
    setSelectedVertexIndices([]);
  }, [selectedSegmentId]);

  /** One vertex picked on its handle; drops a box's vertices. */
  const selectVertex = useCallback(
    (vertexIndex: number | null) => {
      setSelectedVertexIndices([]);
      setSelectedVertexIndex(vertexIndex);
    },
    [setSelectedVertexIndex],
  );

  /** The vertices a box caught; none leaves the selection as it was. */
  const selectVertices = useCallback(
    (indices: number[]) => {
      if (indices.length === 0) return;
      setSelectedVertexIndex(null);
      setSelectedVertexIndices(indices);
    },
    [setSelectedVertexIndex],
  );

  /** ``additive`` is a shift-click or cmd/ctrl-click: toggle, do not replace. */
  function selectSegment(lineId: string, additive = false) {
    setSelectedRegionId(null);
    setSelectedLineId(null);
    mutations.setSaveMessage(null);
    setStripDismissed(false);
    setSelectedVertexIndex(null);
    pairing.selectSegment(lineId, additive);
  }

  /** A box over segments adds them all to the group. */
  function addSegmentsToGroup(lineIds: string[]) {
    if (lineIds.length === 0) return;
    setSelectedRegionId(null);
    setSelectedLineId(null);
    setStripDismissed(false);
    setSelectedVertexIndex(null);
    setSelectedVertexIndices([]);
    pairing.addSegmentsToGroup(lineIds);
  }

  function selectRegion(regionId: string) {
    setSelectedSegmentId(null);
    setSelectedLineId(null);
    setSelectedVertexIndex(null);
    setSelectedRegionId(regionId);
  }

  function selectLine(lineId: string) {
    const selectedLine = layoutLines.find((line) => line.id === lineId);
    setSelectedLineId(lineId);
    setSelectedSegmentId(null);
    setSelectedVertexIndex(null);
    mutations.setSelectedLineSnapshot({
      baseline: selectedLine?.baseline,
      mask: selectedLine?.mask,
    });
  }

  /** Esc and the Select tool: drop every selection and half-drawn shape. */
  const clearSelection = useCallback(() => {
    resetTools();
    setVertexCommitSignal((value) => value + 1);
    setSelectedVertexIndex(null);
    setSelectedVertexIndices([]);
    setSelectedSegmentId(null);
    setSelectedSegmentIds([]);
    setSelectedLineId(null);
    setSelectedRegionId(null);
    setApprovedTextDraft("");
    setStripDismissed(false);
  }, [
    resetTools,
    setSelectedVertexIndex,
    setSelectedSegmentId,
    setSelectedSegmentIds,
    setSelectedLineId,
    setSelectedRegionId,
    setApprovedTextDraft,
    setStripDismissed,
  ]);

  function removeSelectedVertex() {
    if (!selectedSegmentId || selectedVertexIndex === null) return;
    const segment = lines.find((line) => line.id === selectedSegmentId);
    if (!segment) return;
    const nextPoints = removePolygonVertex(segment.points, selectedVertexIndex);
    if (!nextPoints) return;
    setSelectedVertexIndex(null);
    void mutations.updateSegmentPoints(selectedSegmentId, nextPoints);
  }

  /**
   * Every box-selected vertex in one geometry write, so it is one undo step.
   * Refused, polygon kept, when fewer than three vertices would remain.
   */
  function removeSelectedVertices() {
    if (!selectedSegmentId || selectedVertexIndices.length === 0) return;
    const segment = lines.find((line) => line.id === selectedSegmentId);
    if (!segment) return;
    const nextPoints = withoutVertices(segment.points, selectedVertexIndices);
    if (!nextPoints) {
      setLineError?.("A segment needs at least 3 points.");
      return;
    }
    setSelectedVertexIndices([]);
    void mutations.updateSegmentPoints(selectedSegmentId, nextPoints);
  }

  function deleteSelection() {
    if (selectedSegmentId) void mutations.deleteSelectedSegment();
    if (selectedLineId) void mutations.resetSelectedLine();
  }

  return {
    hasSelection: Boolean(selectedSegmentId || selectedLineId),
    vertexCommitSignal,
    selectedVertexIndices,
    selectVertex,
    selectVertices,
    removeSelectedVertices,
    addSegmentsToGroup,
    selectSegment,
    selectLine,
    selectRegion,
    clearSelection,
    removeSelectedVertex,
    deleteSelection,
  };
}
