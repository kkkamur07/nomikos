import { useEffect, useRef, useState } from "react";
import type { LinePoint, LineResponse } from "../../api/client";
import {
  boxFromCorners,
  pointInBox,
  segmentIdsInBox,
  vertexIndicesInBox,
} from "./segmentSelection";
import { useStableCallback } from "./useStableCallback";

/** Screen pixels a press must travel before it is a drag, not a click. */
const DRAG_THRESHOLD_PX = 5;

/**
 * The left-button drags the canvas owns: a Shift+drag box over segments or
 * over the selected segment's vertices, and the Cut tool's line.
 */
export type DragGesture = {
  kind: "box" | "vertexBox" | "cut";
  start: LinePoint;
  end: LinePoint;
  moved: boolean;
};

type DragGestureInput = {
  zoomLevel: number;
  panOverride: boolean;
  /** No drawing tool armed: Shift+drag boxes. */
  selectToolActive: boolean;
  drawingCut: boolean;
  /** The segment a cut would cut; null disables the Cut drag. */
  cutSegmentId: string | null;
  /**
   * The selected segment's points while its vertex handles are up and it is
   * the only one selected; a box that starts inside its bounds picks vertices.
   */
  vertexBoxPoints: LinePoint[] | null;
  lines: LineResponse[];
  onCut: (points: [LinePoint, LinePoint]) => void;
  onBoxSegments: (lineIds: string[]) => void;
  onBoxVertices: (indices: number[]) => void;
};

function insideBounds(point: LinePoint, polygon: LinePoint[]): boolean {
  if (polygon.length === 0) return false;
  const xs = polygon.map(([x]) => x);
  const ys = polygon.map(([, y]) => y);
  return pointInBox(point, {
    minX: Math.min(...xs),
    minY: Math.min(...ys),
    maxX: Math.max(...xs),
    maxY: Math.max(...ys),
  });
}

/** Which drag a press starts, or null when it is not the canvas's. */
export function gestureKindFor(
  input: Pick<
    DragGestureInput,
    | "panOverride"
    | "selectToolActive"
    | "drawingCut"
    | "cutSegmentId"
    | "vertexBoxPoints"
  >,
  point: LinePoint,
  event: { button: number; shiftKey: boolean },
): DragGesture["kind"] | null {
  if (input.panOverride || event.button !== 0) return null;
  if (input.drawingCut) return input.cutSegmentId ? "cut" : null;
  if (!input.selectToolActive || !event.shiftKey) return null;
  return input.vertexBoxPoints && insideBounds(point, input.vertexBoxPoints)
    ? "vertexBox"
    : "box";
}

export function useCanvasDragGesture(input: DragGestureInput) {
  const [gesture, setGesture] = useState<DragGesture | null>(null);
  const gestureRef = useRef<DragGesture | null>(null);
  // Set when a drag finished, so the click the browser sends after it does
  // not also select or toggle the segment under the pointer.
  const swallowClickRef = useRef(false);
  const detachRef = useRef<() => void>(() => {});

  const update = (next: DragGesture | null) => {
    gestureRef.current = next;
    setGesture(next);
  };

  const cancel = useStableCallback(() => {
    detachRef.current();
    update(null);
  });

  const finish = useStableCallback(() => {
    const current = gestureRef.current;
    detachRef.current();
    update(null);
    if (!current || !current.moved) return;
    swallowClickRef.current = true;
    const box = boxFromCorners(current.start, current.end);
    if (current.kind === "cut") {
      input.onCut([current.start, current.end]);
    } else if (current.kind === "box") {
      input.onBoxSegments(segmentIdsInBox(input.lines, box));
    } else if (input.vertexBoxPoints) {
      input.onBoxVertices(vertexIndicesInBox(input.vertexBoxPoints, box));
    }
  });

  const start = useStableCallback(
    (point: LinePoint, event: { button: number; shiftKey: boolean }) => {
      const kind = gestureKindFor(input, point, event);
      if (!kind) return false;
      detachRef.current();
      const onKeyDown = (keyEvent: KeyboardEvent) => {
        if (keyEvent.key === "Escape") cancel();
      };
      // The release can land anywhere, off the canvas included.
      window.addEventListener("pointerup", finish);
      window.addEventListener("keydown", onKeyDown);
      detachRef.current = () => {
        window.removeEventListener("pointerup", finish);
        window.removeEventListener("keydown", onKeyDown);
        detachRef.current = () => {};
      };
      update({ kind, start: point, end: point, moved: false });
      return true;
    },
  );

  const move = useStableCallback((point: LinePoint) => {
    const current = gestureRef.current;
    if (!current) return;
    const travel = Math.hypot(
      point[0] - current.start[0],
      point[1] - current.start[1],
    );
    const moved =
      current.moved ||
      travel > DRAG_THRESHOLD_PX / Math.max(input.zoomLevel, 0.05);
    update({ ...current, end: point, moved });
  });

  // The Cut tool switched off (Esc, another tool) drops its line.
  useEffect(() => {
    if (!input.drawingCut && gestureRef.current?.kind === "cut") cancel();
  }, [input.drawingCut, cancel]);

  useEffect(() => () => detachRef.current(), []);

  return { gesture, start, move, cancel, swallowClickRef };
}
