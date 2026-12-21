import type {
  LayoutLineResponse,
  LinePoint,
  LineResponse,
  LineTranscriptionResponse,
  TextTagSpan,
} from "../../api/client";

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

/** One line's committed Ground truth text (and optional inline tags) change. */
export type TextChange = {
  lineId: string;
  beforeText: string;
  afterText: string;
  beforeTags?: TextTagSpan[];
  afterTags?: TextTagSpan[];
};

/** A layout line's baseline/mask geometry snapshot. */
export type BaselineSnapshot = {
  baseline?: LayoutLineResponse["baseline"];
  mask?: LayoutLineResponse["mask"];
  manual_geometry?: boolean;
};

/** One in-session page step for Edit undo / Edit redo (not Annotation history). */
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
    }
  | {
      /** Line reading-order change: ids before and after. */
      kind: "reorder";
      before: string[];
      after: string[];
    }
  | {
      /** One or more committed Ground truth text / approval edits. */
      kind: "text";
      transcriptionId: string;
      changes: TextChange[];
    }
  | {
      /** Saved manual baseline/mask geometry edit for one line. */
      kind: "baseline";
      lineId: string;
      before: BaselineSnapshot;
      after: BaselineSnapshot;
    };

export function applyLineOrder(
  lines: LineResponse[],
  orderedIds: readonly string[],
): LineResponse[] {
  const byId = new Map(lines.map((line) => [line.id, line]));
  const seen = new Set<string>();
  const ordered: LineResponse[] = [];
  for (const id of orderedIds) {
    const line = byId.get(id);
    if (!line || seen.has(id)) continue;
    seen.add(id);
    ordered.push(line);
  }
  for (const line of lines) {
    if (!seen.has(line.id)) ordered.push(line);
  }
  return ordered.map((line, index) =>
    line.order === index ? line : { ...line, order: index },
  );
}

function applyTextChanges(
  lines: LineResponse[],
  transcriptionId: string,
  changes: readonly TextChange[],
  side: "before" | "after",
): LineResponse[] {
  const byId = new Map(changes.map((change) => [change.lineId, change]));
  return lines.map((line) => {
    const change = byId.get(line.id);
    if (!change) return line;
    const text = side === "before" ? change.beforeText : change.afterText;
    const textTags = side === "before" ? change.beforeTags : change.afterTags;
    const existing = line.line_transcriptions.filter(
      (transcription) => transcription.transcription_kind !== "ground_truth",
    );
    const previousGt = line.line_transcriptions.find(
      (transcription) => transcription.transcription_kind === "ground_truth",
    );
    const nextTranscription: LineTranscriptionResponse = {
      id: previousGt?.id ?? `ground-truth-${line.id}`,
      transcription_id: transcriptionId,
      transcription_kind: "ground_truth",
      text,
      confidence: null,
      ...(textTags === undefined ? {} : { text_tags: textTags }),
    };
    return { ...line, line_transcriptions: [...existing, nextTranscription] };
  });
}

function withBaseline(
  lines: LineResponse[],
  lineId: string,
  snapshot: BaselineSnapshot,
): LineResponse[] {
  return lines.map((line) =>
    line.id === lineId
      ? {
          ...line,
          ...(snapshot.baseline !== undefined
            ? { baseline: snapshot.baseline }
            : {}),
          ...(snapshot.mask !== undefined ? { mask: snapshot.mask } : {}),
          ...(snapshot.manual_geometry !== undefined
            ? { manual_geometry: snapshot.manual_geometry }
            : {}),
        }
      : line,
  );
}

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
    case "reorder":
      return applyLineOrder(lines, edit.after);
    case "text":
      return applyTextChanges(
        lines,
        edit.transcriptionId,
        edit.changes,
        "after",
      );
    case "baseline":
      return withBaseline(lines, edit.lineId, edit.after);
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
    case "reorder":
      return applyLineOrder(lines, edit.before);
    case "text":
      return applyTextChanges(
        lines,
        edit.transcriptionId,
        edit.changes,
        "before",
      );
    case "baseline":
      return withBaseline(lines, edit.lineId, edit.before);
  }
}

/**
 * Rewrites references to a deleted segment's old id after an undo/redo
 * re-created it on the server under a fresh id, so older stack entries
 * continue to target the live segment instead of 404ing.
 */
export function remapSegmentIdInCanvasEdit(
  edit: CanvasEdit,
  oldId: string,
  newId: string,
): CanvasEdit {
  if (oldId === newId) return edit;
  const swap = (id: string) => (id === oldId ? newId : id);
  switch (edit.kind) {
    case "points":
      return edit.segmentId === oldId ? { ...edit, segmentId: newId } : edit;
    case "move":
      return edit.moves.some((move) => move.segmentId === oldId)
        ? {
            ...edit,
            moves: edit.moves.map((move) =>
              move.segmentId === oldId ? { ...move, segmentId: newId } : move,
            ),
          }
        : edit;
    case "create":
    case "delete":
      return edit.line.id === oldId
        ? { ...edit, line: { ...edit.line, id: newId } }
        : edit;
    case "reorder":
      return edit.before.includes(oldId) || edit.after.includes(oldId)
        ? {
            ...edit,
            before: edit.before.map(swap),
            after: edit.after.map(swap),
          }
        : edit;
    case "text":
      return edit.changes.some((change) => change.lineId === oldId)
        ? {
            ...edit,
            changes: edit.changes.map((change) =>
              change.lineId === oldId ? { ...change, lineId: newId } : change,
            ),
          }
        : edit;
    case "baseline":
      return edit.lineId === oldId ? { ...edit, lineId: newId } : edit;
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
