import { useEffect, useRef, useState } from "react";
import type { LinePoint, LineResponse } from "../../api/client";
import {
  boxFromCorners,
  segmentIdsInBox,
  vertexIndicesInBox,
} from "./segmentSelection";
import { useStableCallback } from "./useStableCallback";

/** Screen pixels a press must travel before it is a drag, not a click. */
const DRAG_THRESHOLD_PX = 5;

/**
 * The left-button drags the canvas owns with the Select tool: a Shift+drag
 * rectangle over boxes ("box") or, at point level, over the box's vertices
 * ("vertexBox"); a press on a selected box that moves the selection
 * ("move"); and the Cut tool's line. Every other plain drag pans the page.
 */
export type DragGesture = {
  kind: "box" | "vertexBox" | "move" | "cut";
  start: LinePoint;
  end: LinePoint;
  moved: boolean;
  /** For a move: every box that travels with the pointer. */
  movingIds: string[];
};

/** What the press landed on and with which keys. */
export type DragPress = {
  button: number;
  shiftKey: boolean;
  metaKey?: boolean;
  ctrlKey?: boolean;
  /** The box under the press, or null for empty space. */
  lineId?: string | null;
};

type DragGestureInput = {
  zoomLevel: number;
  panOverride: boolean;
  /** No drawing tool armed: the left button selects and moves. */
  selectToolActive: boolean;
  drawingCut: boolean;
  /** The segment a cut would cut; null disables the Cut drag. */
  cutSegmentId: string | null;
  /** The box's points at point level; null at page level. */
  vertexBoxPoints: LinePoint[] | null;
  /** The boxes picked now (anchor or group), which a press on one moves. */
  selectedIds: readonly string[];
  lines: LineResponse[];
  onCut: (points: [LinePoint, LinePoint]) => void;
  /** A rectangle adds what it touched to the selection. */
  onBoxSegments: (lineIds: string[]) => void;
  onBoxVertices: (indices: number[]) => void;
  onMoveSegments: (lineIds: string[], delta: LinePoint) => void;
};

/**
 * Which drag a press starts, or null when it is not the canvas's: then a
 * plain left drag pans the page, as it did before the selection rectangle.
 * A page is nearly all boxes, so a drag that starts on an unselected one
 * must pan too, or there is almost nowhere left to grab.
 */
export function gestureKindFor(
  input: Pick<
    DragGestureInput,
    | "panOverride"
    | "selectToolActive"
    | "drawingCut"
    | "cutSegmentId"
    | "vertexBoxPoints"
    | "selectedIds"
  >,
  press: DragPress,
): DragGesture["kind"] | null {
  if (input.panOverride || press.button !== 0) return null;
  if (input.drawingCut) return input.cutSegmentId ? "cut" : null;
  if (!input.selectToolActive) return null;
  if (press.shiftKey) return input.vertexBoxPoints ? "vertexBox" : "box";
  // At point level the selected points move from their own handles.
  if (input.vertexBoxPoints || !press.lineId) return null;
  return input.selectedIds.includes(press.lineId) ? "move" : null;
}

/** The offset a move gesture has travelled, in whole image pixels. */
export function moveDelta(gesture: DragGesture | null): LinePoint | null {
  if (!gesture || gesture.kind !== "move" || !gesture.moved) return null;
  return [
    Math.round(gesture.end[0] - gesture.start[0]),
    Math.round(gesture.end[1] - gesture.start[1]),
  ];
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
    } else if (current.kind === "move") {
      const delta = moveDelta(current);
      if (delta) input.onMoveSegments(current.movingIds, delta);
    } else if (input.vertexBoxPoints) {
      input.onBoxVertices(vertexIndicesInBox(input.vertexBoxPoints, box));
    }
  });

  const start = useStableCallback((point: LinePoint, press: DragPress) => {
    const kind = gestureKindFor(input, press);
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
    update({
      kind,
      start: point,
      end: point,
      moved: false,
      movingIds: kind === "move" ? [...input.selectedIds] : [],
    });
    return true;
  });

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
