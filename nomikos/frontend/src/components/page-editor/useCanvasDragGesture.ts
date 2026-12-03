import { useEffect, useRef, useState } from "react";
import type { LinePoint, LineResponse } from "../../api/client";
import {
  boxFromCorners,
  isAdditiveClick,
  segmentIdsInBox,
  vertexIndicesInBox,
} from "./segmentSelection";
import { useStableCallback } from "./useStableCallback";

/** Screen pixels a press must travel before it is a drag, not a click. */
const DRAG_THRESHOLD_PX = 5;

/**
 * The left-button drags the canvas owns with the Select tool: a rectangle
 * from empty space over boxes ("box") or, at point level, over the box's
 * vertices ("vertexBox"); a press on a box that moves the selection
 * ("move"); and the Cut tool's line.
 */
export type DragGesture = {
  kind: "box" | "vertexBox" | "move" | "cut";
  start: LinePoint;
  end: LinePoint;
  moved: boolean;
  /** Shift held at the press: the rectangle adds instead of replacing. */
  additive: boolean;
  /** For a move: every box that travels with the pointer. */
  movingIds: string[];
  /** For a move: the box pressed, selected on release if it was not yet. */
  pressedId: string | null;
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
  onBoxSegments: (lineIds: string[], additive: boolean) => void;
  onBoxVertices: (indices: number[], additive: boolean) => void;
  /** A press on an unselected box that turned into a drag selects it first. */
  onSelectSegment: (lineId: string, additive: boolean) => void;
  onMoveSegments: (lineIds: string[], delta: LinePoint) => void;
};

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
  press: DragPress,
): DragGesture["kind"] | null {
  if (input.panOverride || press.button !== 0) return null;
  if (input.drawingCut) return input.cutSegmentId ? "cut" : null;
  if (!input.selectToolActive) return null;
  if (input.vertexBoxPoints) return "vertexBox";
  return press.lineId ? "move" : "box";
}

/**
 * What a press on a box moves: the whole selection when the box is in it;
 * otherwise the box alone, or the selection plus the box with a modifier.
 */
export function movingIdsFor(
  selectedIds: readonly string[],
  pressedId: string,
  additive: boolean,
): string[] {
  if (selectedIds.includes(pressedId)) return [...selectedIds];
  return additive ? [...selectedIds, pressedId] : [pressedId];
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
      input.onBoxSegments(segmentIdsInBox(input.lines, box), current.additive);
    } else if (current.kind === "move") {
      const delta = moveDelta(current);
      if (current.pressedId && !input.selectedIds.includes(current.pressedId)) {
        input.onSelectSegment(current.pressedId, current.additive);
      }
      if (delta) input.onMoveSegments(current.movingIds, delta);
    } else if (input.vertexBoxPoints) {
      input.onBoxVertices(
        vertexIndicesInBox(input.vertexBoxPoints, box),
        current.additive,
      );
    }
  });

  const start = useStableCallback((point: LinePoint, press: DragPress) => {
    const kind = gestureKindFor(input, press);
    if (!kind) return false;
    const pressedId = kind === "move" ? (press.lineId ?? null) : null;
    // A rectangle adds only with Shift; a press on a box also takes Cmd/Ctrl.
    const additive =
      kind === "move"
        ? isAdditiveClick({ metaKey: false, ctrlKey: false, ...press })
        : press.shiftKey;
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
      additive,
      movingIds: pressedId
        ? movingIdsFor(input.selectedIds, pressedId, additive)
        : [],
      pressedId,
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
