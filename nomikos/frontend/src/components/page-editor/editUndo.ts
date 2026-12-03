import type { LinePoint, LineResponse } from "../../api/client";

/** The geometry a move changes: the outline and the baseline with it. */
export type SegmentGeometry = {
  points: LinePoint[];
  baseline: LineResponse["baseline"];
};

/** One segment of a group move, before and after. */
export type SegmentMove = {
  segmentId: string;
  before: SegmentGeometry;
  after: SegmentGeometry;
};

/** One in-session canvas step for Edit undo / Edit redo (not Annotation history). */
export type CanvasEdit =
  | {
      kind: "points";
      segmentId: string;
      before: LinePoint[];
      after: LinePoint[];
    }
  | {
      /** Several segments dragged or nudged together: one step to undo. */
      kind: "move";
      moves: SegmentMove[];
    }
  | {
      kind: "create";
      line: LineResponse;
    }
  | {
      kind: "delete";
      line: LineResponse;
    };

export function applyCanvasEdit(
  lines: LineResponse[],
  edit: CanvasEdit,
): LineResponse[] {
  switch (edit.kind) {
    case "points":
      return withPoints(lines, edit.segmentId, edit.after);
    case "move":
      return withGeometry(lines, edit.moves, "after");
    case "create":
      return mergeLine(lines, edit.line);
    case "delete":
      return lines.filter((line) => line.id !== edit.line.id);
  }
}

export function applyCanvasEditInverse(
  lines: LineResponse[],
  edit: CanvasEdit,
): LineResponse[] {
  switch (edit.kind) {
    case "points":
      return withPoints(lines, edit.segmentId, edit.before);
    case "move":
      return withGeometry(lines, edit.moves, "before");
    case "create":
      return lines.filter((line) => line.id !== edit.line.id);
    case "delete":
      return mergeLine(lines, edit.line);
  }
}

/** A points edit marks the Segment manual, whichever way it is replayed. */
function withPoints(
  lines: LineResponse[],
  segmentId: string,
  points: LinePoint[],
): LineResponse[] {
  return lines.map((line) =>
    line.id === segmentId
      ? { ...line, points, source: "manual" as const }
      : line,
  );
}

/** Each moved segment's outline and baseline, on the given side of the move. */
function withGeometry(
  lines: LineResponse[],
  moves: readonly SegmentMove[],
  side: "before" | "after",
): LineResponse[] {
  const byId = new Map(moves.map((move) => [move.segmentId, move[side]]));
  return lines.map((line) => {
    const geometry = byId.get(line.id);
    return geometry
      ? { ...line, ...geometry, source: "manual" as const }
      : line;
  });
}

function mergeLine(lines: LineResponse[], saved: LineResponse): LineResponse[] {
  const without = lines.filter((line) => line.id !== saved.id);
  return [...without, saved].sort((a, b) => a.order - b.order);
}

export function pushEditOntoStack(
  stack: CanvasEdit[],
  edit: CanvasEdit,
  maxSize = 50,
): CanvasEdit[] {
  const next = [...stack, edit];
  if (next.length <= maxSize) return next;
  return next.slice(next.length - maxSize);
}
