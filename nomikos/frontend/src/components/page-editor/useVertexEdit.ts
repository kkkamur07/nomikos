import {
  useEffect,
  useRef,
  useState,
  type MouseEvent,
  type PointerEvent,
} from "react";
import type { LinePoint, LineResponse } from "../../api/client";
import {
  isAdditiveClick,
  translateVertices,
  vertexSelectionAfterClick,
} from "./segmentSelection";
import { useStableCallback } from "./useStableCallback";

/** Screen pixels a pressed vertex must travel before it starts to follow. */
const VERTEX_DRAG_THRESHOLD_PX = 3;

type VertexEdit = {
  segmentId: string;
  points: LinePoint[];
  /** The handle pressed: it follows the pointer, the others keep its offset. */
  draggedIndex: number | null;
  pendingVertexIndex: number | null;
  /** Every vertex that moves with the pressed one (the selection). */
  movingIndices: number[];
  /** The outline as it was when the press began, to offset from. */
  basePoints: LinePoint[];
  /** The selection to keep if the press ends without a drag. */
  clickSelection: number[];
};

type CommitOptions = {
  selectedVertices?: number[];
  clearInteracting?: boolean;
};

type VertexEditInput = {
  lines: LineResponse[];
  selectedSegmentId: string | null;
  segmentVertexEditEnabled: boolean;
  /** The picked vertices; a press on one of them drags them all. */
  selectedVertexIndices: readonly number[];
  zoomLevel: number;
  /** Bumped by Esc and the Select tool: finish or drop the edit in progress. */
  commitSignal: number;
  onSelectedVerticesChange: (indices: number[]) => void;
  onSegmentPointsChange: (
    segmentId: string,
    points: LinePoint[],
  ) => void | Promise<void>;
};

/** One pointer move during a press: arm the drag past the threshold, or move. */
function movedVertexEdit(
  current: VertexEdit,
  point: LinePoint,
  zoomLevel: number,
): VertexEdit {
  if (current.pendingVertexIndex !== null && current.draggedIndex === null) {
    const anchor = current.points[current.pendingVertexIndex];
    // The threshold is in screen pixels: in image units it would grow into a
    // dead zone as the page is zoomed in.
    const moved =
      Math.hypot(point[0] - anchor[0], point[1] - anchor[1]) >
      VERTEX_DRAG_THRESHOLD_PX / Math.max(zoomLevel, 0.05);
    if (!moved) return current;
    return {
      ...current,
      draggedIndex: current.pendingVertexIndex,
      pendingVertexIndex: null,
    };
  }
  if (current.draggedIndex === null) return current;
  const anchor = current.basePoints[current.draggedIndex];
  const nextPoints = translateVertices(
    current.basePoints,
    current.movingIndices,
    [point[0] - anchor[0], point[1] - anchor[1]],
  );
  return { ...current, points: nextPoints };
}

/**
 * What a press on a handle does to the selection: a plain press on a picked
 * vertex keeps the group (so it can be dragged), a plain press elsewhere
 * picks that one, a modified press toggles. ``moving`` is what a drag moves;
 * ``afterClick`` is the selection if the press ends where it began.
 */
function pressedSelection(
  current: readonly number[],
  index: number,
  additive: boolean,
): { moving: number[]; afterClick: number[] } {
  if (additive) {
    const toggled = vertexSelectionAfterClick(current, index, true);
    return {
      moving: toggled.includes(index) ? toggled : [],
      afterClick: toggled,
    };
  }
  if (current.includes(index)) {
    return { moving: [...current], afterClick: [index] };
  }
  return { moving: [index], afterClick: [index] };
}

/**
 * The vertex handles at point level: press, drag past a threshold, release to
 * commit, and every picked vertex moves with the pressed one; click an edge
 * to insert a vertex; Delete removes the picked ones.
 *
 * Every handler it returns is stable, and the effects depend only on the
 * signals that should re-run them. A parent re-render that hands in a fresh
 * `onSegmentPointsChange` therefore neither re-runs the commit effect (which
 * would cancel a press in progress) nor re-renders the memoised canvas.
 */
/** The selected segment's points: the edit in progress, else as saved. */
function pointsOnScreen(
  vertexEdit: VertexEdit | null,
  selectedSegmentId: string | null,
  lines: LineResponse[],
): LinePoint[] | null {
  if (vertexEdit?.segmentId === selectedSegmentId) return vertexEdit.points;
  return lines.find((line) => line.id === selectedSegmentId)?.points ?? null;
}

export function useVertexEdit({
  lines,
  selectedSegmentId,
  segmentVertexEditEnabled,
  selectedVertexIndices,
  zoomLevel,
  commitSignal,
  onSelectedVerticesChange,
  onSegmentPointsChange,
}: VertexEditInput) {
  const [vertexEdit, setVertexEdit] = useState<VertexEdit | null>(null);
  const vertexInteractingRef = useRef(false);
  const vertexEditRef = useRef(vertexEdit);
  vertexEditRef.current = vertexEdit;
  const vertexEditPoints = pointsOnScreen(vertexEdit, selectedSegmentId, lines);
  const draggedVertexIndex = vertexEdit?.draggedIndex ?? null;
  const pendingVertexIndex = vertexEdit?.pendingVertexIndex ?? null;
  const isVertexInteracting =
    pendingVertexIndex !== null || draggedVertexIndex !== null;

  useEffect(() => {
    if (!segmentVertexEditEnabled || !selectedSegmentId) {
      setVertexEdit(null);
      vertexInteractingRef.current = false;
    }
  }, [segmentVertexEditEnabled, selectedSegmentId]);

  const selectVertices = useStableCallback(onSelectedVerticesChange);
  const selectVertex = useStableCallback((vertexIndex: number | null) =>
    onSelectedVerticesChange(vertexIndex === null ? [] : [vertexIndex]),
  );

  const commitVertexEdit = useStableCallback(
    (segmentId: string, points: LinePoint[], options?: CommitOptions) => {
      setVertexEdit({
        segmentId,
        points,
        draggedIndex: null,
        pendingVertexIndex: null,
        movingIndices: [],
        basePoints: points,
        clickSelection: [],
      });
      if (options?.selectedVertices) selectVertices(options.selectedVertices);
      void Promise.resolve(onSegmentPointsChange(segmentId, points)).finally(
        () => {
          setVertexEdit((latest) =>
            latest?.segmentId === segmentId ? null : latest,
          );
          if (options?.clearInteracting) {
            vertexInteractingRef.current = false;
          }
        },
      );
    },
  );

  useEffect(() => {
    if (commitSignal === 0) return;
    const current = vertexEditRef.current;
    if (!current) return;
    if (current.draggedIndex === null) {
      vertexInteractingRef.current = false;
      setVertexEdit(null);
      return;
    }
    commitVertexEdit(current.segmentId, current.points, {
      clearInteracting: true,
    });
  }, [commitSignal, commitVertexEdit]);

  useEffect(() => {
    if (!isVertexInteracting) return;
    const finishInteraction = () => {
      const current = vertexEditRef.current;
      if (!current || current.draggedIndex === null) {
        // Click without drag: settle the selection (Delete removes it later).
        if (current && current.pendingVertexIndex !== null) {
          selectVertices(current.clickSelection);
          setVertexEdit(null);
        }
        vertexInteractingRef.current = false;
        return;
      }
      commitVertexEdit(current.segmentId, current.points, {
        selectedVertices: current.movingIndices,
        clearInteracting: true,
      });
    };
    window.addEventListener("pointerup", finishInteraction);
    window.addEventListener("mouseup", finishInteraction);
    return () => {
      window.removeEventListener("pointerup", finishInteraction);
      window.removeEventListener("mouseup", finishInteraction);
    };
  }, [isVertexInteracting, commitVertexEdit, selectVertices]);

  const onVertexPointerDown = useStableCallback(
    (vertexIndex: number, event: PointerEvent<SVGCircleElement>) => {
      if (!selectedSegmentId) return;
      if (!vertexEditPoints || vertexEditPoints.length < 3) return;
      const { moving, afterClick } = pressedSelection(
        selectedVertexIndices,
        vertexIndex,
        isAdditiveClick(event),
      );
      // A modified press that drops the vertex out of the group moves nothing.
      if (moving.length === 0) {
        selectVertices(afterClick);
        return;
      }
      vertexInteractingRef.current = true;
      event.currentTarget.setPointerCapture?.(event.pointerId);
      selectVertices(moving);
      setVertexEdit({
        segmentId: selectedSegmentId,
        points: [...vertexEditPoints],
        draggedIndex: null,
        pendingVertexIndex: vertexIndex,
        movingIndices: moving,
        basePoints: [...vertexEditPoints],
        clickSelection: afterClick,
      });
    },
  );

  // A click on a point the press did not take: plain picks it, a modifier
  // toggles it, the same as a click on a box.
  const onVertexClick = useStableCallback(
    (vertexIndex: number, event: MouseEvent<SVGElement>) => {
      selectVertices(
        vertexSelectionAfterClick(
          selectedVertexIndices,
          vertexIndex,
          isAdditiveClick(event),
        ),
      );
    },
  );

  const onVertexPointerMove = useStableCallback((point: LinePoint) => {
    setVertexEdit((current) =>
      current ? movedVertexEdit(current, point, zoomLevel) : current,
    );
  });

  const onInsertVertexOnEdge = useStableCallback((nextPoints: LinePoint[]) => {
    if (!selectedSegmentId) return;
    commitVertexEdit(selectedSegmentId, nextPoints, { selectedVertices: [] });
  });

  return {
    editingSegmentId: vertexEdit?.segmentId ?? null,
    vertexEditPoints,
    draggedVertexIndex,
    pendingVertexIndex,
    isVertexInteracting,
    vertexInteractingRef,
    selectVertex,
    onVertexPointerDown,
    onVertexClick,
    onVertexPointerMove,
    onInsertVertexOnEdge,
  };
}
