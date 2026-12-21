import { useCallback, useEffect, useState } from "react";
import type {
  LayoutLineResponse,
  LinePoint,
  LineResponse,
} from "../../../api/client";
import { segmentsInNumberOrder } from "../segmentNumbering";
import {
  escapeStep,
  selectedSegmentIdsOf,
  translateVertices,
  vertexSelectionAfterBox,
  vertexSelectionAfterClick,
  withoutVertices,
} from "../segmentSelection";
import type { SetState } from "./editorHookTypes";
import type { useLayoutMutations } from "./useLayoutMutations";
import type { usePairingState } from "./usePairingState";

type EditorSelectionInput = {
  lines: LineResponse[];
  layoutLines: LayoutLineResponse[];
  pairing: ReturnType<typeof usePairingState>;
  mutations: ReturnType<typeof useLayoutMutations>;
  setStripDismissed?: SetState<boolean>;
  setSelectedRegionId: SetState<string | null>;
  /** Back to the Select tool, with no menu left open. */
  resetTools: () => void;
  /** Where a refused vertex removal says why. */
  setLineError?: SetState<string | null>;
};

export type SelectionLevel = "page" | "points";

/**
 * One way to select at two levels. At page level a click, a box or Cmd+A
 * picks line boxes (the pairing state's anchor and group); a double-click on
 * a box enters point level for that box, where the same gestures pick its
 * vertices. Esc steps back out one layer at a time.
 *
 * The level is derived rather than stored: point level holds only while the
 * box it was entered for is still the one selected, so any path that selects
 * something else (a transcript row, a merge, a page turn) leaves it for free.
 */
export function useEditorSelection({
  lines,
  layoutLines,
  pairing,
  mutations,
  setStripDismissed,
  setSelectedRegionId,
  resetTools,
  setLineError,
}: EditorSelectionInput) {
  const {
    selectedSegmentId,
    selectedSegmentIds,
    setSelectedSegmentId,
    setSelectedSegmentIds,
    setApprovedTextDraft,
  } = pairing;
  const { selectedLineId, setSelectedLineId } = mutations;
  const [vertexCommitSignal, setVertexCommitSignal] = useState(0);
  const [pointOwnerId, setPointOwnerId] = useState<string | null>(null);
  const level: SelectionLevel =
    pointOwnerId !== null &&
    pointOwnerId === selectedSegmentId &&
    selectedSegmentIds.length === 0
      ? "points"
      : "page";
  // Leaving the box ends point level for good: selecting it again later is a
  // plain selection, and only a double-click brings its points back.
  useEffect(() => {
    if (pointOwnerId !== null && level === "page") setPointOwnerId(null);
  }, [pointOwnerId, level]);
  // The picked vertices are only ever about the box at point level, so they
  // go when it changes.
  const [selectedVertexIndices, setSelectedVertexIndices] = useState<number[]>(
    [],
  );
  useEffect(() => {
    setSelectedVertexIndices([]);
  }, [selectedSegmentId, level]);

  /** A click on a vertex handle: replace, or toggle when ``additive``. */
  const selectVertex = useCallback(
    (vertexIndex: number | null, additive = false) => {
      setSelectedVertexIndices((current) =>
        vertexIndex === null
          ? []
          : vertexSelectionAfterClick(current, vertexIndex, additive),
      );
    },
    [],
  );

  /** The whole vertex selection at once, as a drag on the handles leaves it. */
  const setVertexSelection = useCallback((indices: number[]) => {
    setSelectedVertexIndices(indices);
  }, []);

  /** The vertices a box caught: replace, or add when ``additive``. */
  const selectVertices = useCallback((indices: number[], additive = false) => {
    setSelectedVertexIndices((current) =>
      vertexSelectionAfterBox(current, indices, additive),
    );
  }, []);

  function focusSegments() {
    setSelectedRegionId(null);
    setSelectedLineId(null);
    mutations.setSaveMessage(null);
    setStripDismissed?.(false);
  }

  /** ``additive`` is a shift-click or cmd/ctrl-click: toggle, do not replace. */
  function selectSegment(lineId: string, additive = false) {
    focusSegments();
    pairing.selectSegment(lineId, additive);
  }

  /** A box over segments: replace the selection, or add when ``additive``. */
  function addSegmentsToGroup(lineIds: string[], additive = true) {
    if (lineIds.length === 0 && additive) return;
    focusSegments();
    pairing.addSegmentsToGroup(lineIds, additive);
  }

  /** Double-click on a box: that box alone, with its vertices to pick. */
  function enterPointLevel(lineId: string) {
    focusSegments();
    if (selectedSegmentId !== lineId || selectedSegmentIds.length > 0) {
      pairing.selectSegment(lineId, false);
    }
    setPointOwnerId(lineId);
    setSelectedVertexIndices([]);
  }

  /** Back to page level, the box still selected. */
  const leavePointLevel = useCallback(() => {
    setVertexCommitSignal((value) => value + 1);
    setPointOwnerId(null);
    setSelectedVertexIndices([]);
  }, []);

  /** Cmd/Ctrl+A: every vertex of the box, or every box on the page. */
  function selectAll() {
    if (level === "points") {
      const owner = lines.find((line) => line.id === selectedSegmentId);
      if (owner)
        setSelectedVertexIndices(owner.points.map((_, index) => index));
      return;
    }
    if (lines.length === 0) return;
    focusSegments();
    pairing.addSegmentsToGroup(
      segmentsInNumberOrder(lines).map((line) => line.id),
      false,
    );
  }

  function selectRegion(regionId: string) {
    setSelectedSegmentId(null);
    setSelectedLineId(null);
    setSelectedRegionId(regionId);
  }

  function selectLine(lineId: string) {
    const selectedLine = layoutLines.find((line) => line.id === lineId);
    setSelectedLineId(lineId);
    setSelectedSegmentId(null);
    mutations.setSelectedLineSnapshot({
      baseline: selectedLine?.baseline,
      mask: selectedLine?.mask,
    });
  }

  /** The Select tool and the last Esc: drop every selection and half-drawn shape. */
  const clearSelection = useCallback(() => {
    resetTools();
    setVertexCommitSignal((value) => value + 1);
    setPointOwnerId(null);
    setSelectedVertexIndices([]);
    setSelectedSegmentId(null);
    setSelectedSegmentIds([]);
    setSelectedLineId(null);
    setSelectedRegionId(null);
    setApprovedTextDraft("");
    setStripDismissed?.(false);
  }, [
    resetTools,
    setSelectedSegmentId,
    setSelectedSegmentIds,
    setSelectedLineId,
    setSelectedRegionId,
    setApprovedTextDraft,
    setStripDismissed,
  ]);

  /** Esc: one layer at a time, see escapeStep. */
  function escape() {
    const step = escapeStep({
      pointLevel: level === "points",
      selectedVertexCount: selectedVertexIndices.length,
    });
    if (step === "clearVertices") {
      setVertexCommitSignal((value) => value + 1);
      setSelectedVertexIndices([]);
    } else if (step === "leavePoints") {
      leavePointLevel();
    } else {
      clearSelection();
    }
  }

  /**
   * Every picked vertex in one geometry write, so it is one undo step.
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

  /** Arrow keys: the picked vertices, or every picked box, by ``delta``. */
  function nudge(delta: LinePoint) {
    if (level === "points") {
      if (!selectedSegmentId || selectedVertexIndices.length === 0) return;
      const segment = lines.find((line) => line.id === selectedSegmentId);
      if (!segment) return;
      void mutations.updateSegmentPoints(
        selectedSegmentId,
        translateVertices(segment.points, selectedVertexIndices, delta),
      );
      return;
    }
    const ids = selectedSegmentIdsOf({
      anchorId: selectedSegmentId,
      groupIds: selectedSegmentIds,
    });
    if (ids.length > 0) void mutations.moveSegments(ids, delta);
  }

  function deleteSelection() {
    if (selectedSegmentId) void mutations.deleteSelectedSegment();
    if (selectedLineId) void mutations.resetSelectedLine();
  }

  const canNudge =
    level === "points"
      ? selectedVertexIndices.length > 0
      : Boolean(selectedSegmentId) || selectedSegmentIds.length > 0;

  return {
    hasSelection: Boolean(selectedSegmentId || selectedLineId),
    level,
    canNudge,
    vertexCommitSignal,
    selectedVertexIndices,
    selectVertex,
    selectVertices,
    setVertexSelection,
    removeSelectedVertices,
    addSegmentsToGroup,
    selectSegment,
    selectLine,
    selectRegion,
    enterPointLevel,
    leavePointLevel,
    selectAll,
    clearSelection,
    escape,
    nudge,
    deleteSelection,
  };
}
