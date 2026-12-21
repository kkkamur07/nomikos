import { useCallback, useRef } from "react";
import {
  api,
  type LinePoint,
  type LineResponse,
  type PartLayoutResponse,
} from "../../../api/client";
import type { JobCompletionEvent } from "../../../context/BackgroundJobsContext";
import { invalidateAfter } from "../../../api/resources";
import {
  cleanPolygonPoints,
  normalizeGeometryPoints,
  withGeometryPoints,
} from "../canvasGeometry";
import type { SegmentMove } from "../editUndo";
import { translatePoints } from "../segmentSelection";
import { withServerOrders } from "../segmentNumbering";
import {
  errorMessage,
  layoutMutationMessage,
  showPairing,
  type PairingProgressSetter,
  type SetState,
  type TextLinesSetter,
  type TrackJobAndWait,
} from "./editorHookTypes";
import { useAutoSegment } from "./useAutoSegment";
import { useBaselineEdit } from "./useBaselineEdit";
import { isRegionEdit, useCanvasUndo } from "./useCanvasUndo";
import { mergeSavedLine, syncLayoutLinesFromSegments } from "./utils";

export type { RegionEdit } from "./useCanvasUndo";

type LayoutMutationsInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  layout: PartLayoutResponse;
  setLayout: SetState<PartLayoutResponse>;
  lines: LineResponse[];
  setLines: SetState<LineResponse[]>;
  setLineError: SetState<string | null>;
  setTextLines: TextLinesSetter;
  setPairingProgress: PairingProgressSetter;
  setPairingError: SetState<string | null>;
  selectedSegmentId: string | null;
  setSelectedSegmentId: SetState<string | null>;
  setApprovedTextDraft: SetState<string>;
  /**
   * Null only while the segment catalog is empty or failed to load: then
   * `model_id` is not sent and the backend resolves its own default. Once
   * the catalog loads the picker always holds one of its ids.
   */
  selectedSegmentModelId?: string | null;
  onDrawComplete: () => void;
  /**
   * Where a refused submission is explained. It is a standing line rather than
   * the error toast, because "no inference host had capacity" is something the
   * researcher has to act on, and a toast is gone before they can.
   */
  setSubmissionRefusal: SetState<string | null>;
  subscribeToJobCompletion?: (
    listener: (event: JobCompletionEvent) => void,
  ) => () => void;
  trackJobAndWait: TrackJobAndWait;
  /** Whether a tag is still in the vocabulary, for undo (ADR 0015). */
  isLiveTag?: (tagId: string) => boolean;
};

type SavedMovePosition = {
  geometry: SegmentMove["before"];
  source: LineResponse["source"];
  pending: number;
};

function samePoints(before: LinePoint[], after: LinePoint[]): boolean {
  return (
    before.length === after.length &&
    before.every(
      (point, index) =>
        point[0] === after[index][0] && point[1] === after[index][1],
    )
  );
}

export function useLayoutMutations({
  projectId,
  documentId,
  partId,
  layout,
  setLayout,
  lines,
  setLines,
  setLineError,
  setTextLines,
  setPairingProgress,
  setPairingError,
  selectedSegmentId,
  setSelectedSegmentId,
  setApprovedTextDraft,
  selectedSegmentModelId = null,
  onDrawComplete,
  setSubmissionRefusal,
  subscribeToJobCompletion,
  trackJobAndWait,
  isLiveTag,
}: LayoutMutationsInput) {
  const linesRef = useRef(lines);
  linesRef.current = lines;
  // The tail of the queued group moves; see moveSegments.
  const moveQueueRef = useRef<Promise<void>>(Promise.resolve());
  // Per box with queued moves: the position the last saved move left and how
  // many moves are still queued, the rollback when a failed move's re-read
  // fails too. A box leaves the map once its queue drains.
  const moveSavedRef = useRef(new Map<string, SavedMovePosition>());
  // Per box: bumped when a queued move fails, so the moves queued behind it
  // for that box are dropped rather than written over the rollback.
  const moveEpochRef = useRef(new Map<string, number>());
  // Boxes whose failed move is being re-read from the server. Until the box
  // is restored, a new move would build on the failed position, so it is
  // ignored.
  const moveResyncRef = useRef(new Set<string>());

  /**
   * Called once per committed write, after the server has taken it.
   *
   * The editor keeps its own copies of the Segments and layout, so a write here
   * is visible on the page without any cache doing anything - which is exactly
   * why the two reads that are *also* copies of it were being left behind.
   */
  const notePartContentChanged = useCallback(() => {
    if (!projectId || !documentId) return;
    invalidateAfter.partContentChanged(projectId, documentId);
  }, [projectId, documentId]);

  const applyLocalLines = useCallback(
    (nextLines: LineResponse[]) => {
      // Ahead of the re-render, so a second write in the same tick builds on
      // this one rather than on the render's snapshot.
      linesRef.current = nextLines;
      setLines(nextLines);
      setLayout((current) => syncLayoutLinesFromSegments(current, nextLines));
    },
    [setLines, setLayout],
  );

  const selectedSegmentIdRef = useRef(selectedSegmentId);
  selectedSegmentIdRef.current = selectedSegmentId;

  const undo = useCanvasUndo({
    projectId,
    documentId,
    partId,
    linesRef,
    applyLocalLines,
    blocks: layout.blocks,
    selectedSegmentId,
    setSelectedSegmentId,
    subscribeToJobCompletion,
    isLiveTag,
    onTextReplayed: (edit, direction) => {
      const side = direction === "undo" ? "before" : "after";
      const match = edit.changes.find(
        (change) => change.lineId === selectedSegmentIdRef.current,
      );
      if (match) {
        setApprovedTextDraft(
          side === "before" ? match.beforeText : match.afterText,
        );
      }
      if (edit.changes.length === 1) {
        const only = edit.changes[0];
        setSelectedSegmentId(only.lineId);
        setApprovedTextDraft(
          side === "before" ? only.beforeText : only.afterText,
        );
        const target = window.document.querySelector<HTMLTextAreaElement>(
          `.pe-transcript-row[data-line-id="${only.lineId}"] textarea`,
        );
        target?.focus({ preventScroll: true });
      }
    },
  });
  const { recordEdit, trackPendingWrite } = undo;

  /**
   * Take the server's reading order after a create or delete. The server
   * renumbers every Segment after the one it inserted or removed (ADR 0008)
   * and returns only that one, so the shifted orders are read back. A failed
   * read leaves the local orders, which still number the Page in the same
   * sequence, just not densely.
   */
  async function syncServerOrders() {
    if (!projectId || !documentId || !partId) return;
    try {
      const serverLines = await api.listPartLines(
        projectId,
        documentId,
        partId,
      );
      applyLocalLines(withServerOrders(linesRef.current, serverLines));
    } catch {
      // Display numbering is a dense rank and does not depend on this read.
    }
  }

  /** Region writes renumber the Page, so the layout and Segments are re-read. */
  async function reloadAfterRegionWrite(
    projectId: string,
    documentId: string,
    partId: string,
  ) {
    const [nextLayout, nextLines] = await Promise.all([
      api.getPartLayout(projectId, documentId, partId),
      api.listPartLines(projectId, documentId, partId),
    ]);
    linesRef.current = nextLines;
    setLayout(nextLayout);
    setLines(nextLines);
  }

  const baseline = useBaselineEdit({
    projectId,
    documentId,
    partId,
    layout,
    setLayout,
    setLines,
    setLineError,
    notePartContentChanged,
    onRecordEdit: recordEdit,
    trackPendingWrite,
  });

  const autoSegment = useAutoSegment({
    projectId,
    documentId,
    partId,
    lineCount: lines.length,
    setLines,
    setLayout,
    setTextLines,
    setPairingProgress,
    setPairingError,
    setSubmissionRefusal,
    selectedSegmentModelId,
    trackJobAndWait,
    notePartContentChanged,
    clearEditStacks: undo.clearEditStacks,
    onSegmentsReloaded: () => {
      baseline.setSelectedLineId(null);
      setSelectedSegmentId(null);
      baseline.setSelectedLineSnapshot(null);
      setApprovedTextDraft("");
    },
  });

  /**
   * The pairing read that follows a committed segment write. It runs after
   * the write, outside its rollback: a failure here is a stale pairing view,
   * not a failed write, so it only reports.
   */
  async function refreshPairing(
    projectId: string,
    documentId: string,
    partId: string,
  ) {
    try {
      const pairing = await api.getPagePairing(projectId, documentId, partId);
      showPairing(pairing, setTextLines, setPairingProgress);
    } catch (err) {
      setPairingError(errorMessage(err, "Pairing could not be refreshed."));
    }
  }

  async function replaceWithManualLine(
    kind: "rectangle" | "polygon",
    points: LinePoint[],
  ) {
    if (!projectId || !documentId || !partId) return;
    await trackPendingWrite(
      (async () => {
        try {
          // No `order`: the server places the Segment where it sits on the Page
          // and renumbers the ones after it (ADR 0008).
          const saved = await api.createPartLine(
            projectId,
            documentId,
            partId,
            {
              kind,
              points,
            },
          );
          // Merge into the segments as they are *now*, not as they were when the
          // request went out: an edit that landed while it was in flight must
          // survive, the way undo/redo already reads `linesRef`.
          applyLocalLines(mergeSavedLine(linesRef.current, saved));
          recordEdit({ kind: "create", line: saved });
          notePartContentChanged();
          setLineError(null);
          onDrawComplete();
          await syncServerOrders();
        } catch (err) {
          setLineError(
            layoutMutationMessage(err, "Failed to save Segment geometry."),
          );
        }
      })(),
    );
  }

  async function updateSegmentPoints(segmentId: string, points: LinePoint[]) {
    if (!projectId || !documentId || !partId) return;
    const cleanedPoints = cleanPolygonPoints(points);
    if (cleanedPoints.length < 3) {
      setLineError("A segment needs at least 3 points.");
      return;
    }
    // The segments as they are now: a second commit in the same render must
    // build on the first, not on the render's snapshot.
    const previousSegment = linesRef.current.find(
      (line) => line.id === segmentId,
    );
    if (!previousSegment) return;
    const before = previousSegment.points;
    if (samePoints(before, cleanedPoints)) return;

    applyLocalLines(
      linesRef.current.map((line) =>
        line.id === segmentId
          ? { ...line, points: cleanedPoints, source: "manual" as const }
          : line,
      ),
    );
    await trackPendingWrite(
      (async () => {
        try {
          const saved = await api.patchPartLine(
            projectId,
            documentId,
            partId,
            segmentId,
            { points: cleanedPoints },
          );
          // Merging into the optimistic snapshot would revert any edit made while
          // the patch was in flight.
          applyLocalLines(mergeSavedLine(linesRef.current, saved));
          recordEdit({
            kind: "points",
            segmentId,
            before,
            after: cleanedPoints,
          });
          notePartContentChanged();
          setLineError(null);
        } catch (err) {
          // Revert only this segment, against the segments as they are now: an edit to
          // a different segment that landed while the patch was in flight must survive.
          applyLocalLines(
            linesRef.current.map((line) =>
              line.id === segmentId
                ? { ...line, points: before, source: previousSegment.source }
                : line,
            ),
          );
          setLineError(layoutMutationMessage(err));
        }
      })(),
    );
  }

  /**
   * Several segments moved by one offset, outline and baseline together, as
   * a single undo step. One request per segment (there is no batch geometry
   * route); a segment whose write fails is re-read and shows what the server
   * holds, and only the ones the server took are recorded.
   */
  async function moveSegments(segmentIds: string[], delta: LinePoint) {
    if (!projectId || !documentId || !partId) return;
    if (delta[0] === 0 && delta[1] === 0) return;
    if (segmentIds.some((id) => moveResyncRef.current.has(id))) return;
    const chosen = new Set(segmentIds);
    const moved = linesRef.current.filter((line) => chosen.has(line.id));
    const moves: SegmentMove[] = moved.map((line) => ({
      segmentId: line.id,
      before: { points: line.points, baseline: line.baseline },
      after: {
        points: translatePoints(line.points, delta),
        baseline: line.baseline
          ? (withGeometryPoints(
              line.baseline,
              translatePoints(normalizeGeometryPoints(line.baseline), delta),
            ) as LineResponse["baseline"])
          : line.baseline,
      },
    }));
    if (moves.length === 0) return;
    // A box with nothing queued shows what the server holds, so that is its
    // last saved position until one of these writes lands.
    for (const line of moved) {
      const saved = moveSavedRef.current.get(line.id);
      if (saved) saved.pending += 1;
      else
        moveSavedRef.current.set(line.id, {
          geometry: { points: line.points, baseline: line.baseline },
          source: line.source,
          pending: 1,
        });
    }
    const epochs = new Map(
      moves.map((move) => [
        move.segmentId,
        moveEpochRef.current.get(move.segmentId) ?? 0,
      ]),
    );
    const afterById = new Map(moves.map((move) => [move.segmentId, move]));
    applyLocalLines(
      linesRef.current.map((line) => {
        const move = afterById.get(line.id);
        return move
          ? { ...line, ...move.after, source: "manual" as const }
          : line;
      }),
    );
    // Shown at once, saved in press order: each move's writes and its history
    // entry wait for the move before it, so a quick run of arrow presses can
    // never leave the server (or the undo stack) at an older position.
    const write = trackPendingWrite(
      moveQueueRef.current.then(() =>
        saveMove(projectId, documentId, partId, moves, epochs),
      ),
    );
    moveQueueRef.current = write.catch(() => undefined);
    await write;
  }

  async function saveMove(
    projectId: string,
    documentId: string,
    partId: string,
    queued: SegmentMove[],
    epochs: Map<string, number>,
  ) {
    // A box whose earlier queued move failed is already back at its saved
    // position; this move was built on the failed one, so it is dropped.
    const moves = queued.filter(
      (move) =>
        (moveEpochRef.current.get(move.segmentId) ?? 0) ===
        epochs.get(move.segmentId),
    );
    const results = await Promise.allSettled(
      moves.map((move) =>
        api.patchPartLine(projectId, documentId, partId, move.segmentId, {
          points: move.after.points,
          ...(move.after.baseline ? { baseline: move.after.baseline } : {}),
        }),
      ),
    );
    const failed = new Set<string>();
    let firstError: unknown = null;
    results.forEach((result, index) => {
      const { segmentId, after } = moves[index];
      const saved = moveSavedRef.current.get(segmentId);
      if (result.status === "rejected") {
        failed.add(segmentId);
        firstError ??= result.reason;
        moveEpochRef.current.set(
          segmentId,
          (moveEpochRef.current.get(segmentId) ?? 0) + 1,
        );
      } else if (saved) {
        saved.geometry = after;
        saved.source = "manual";
      }
    });
    if (failed.size > 0) {
      // Another write (a vertex save, say) may have landed while this move
      // was pending, so the failed boxes show what the server now holds.
      // Without that read, the last position a move saved is the best guess.
      for (const segmentId of failed) moveResyncRef.current.add(segmentId);
      let serverLines: Map<string, LineResponse> | null = null;
      try {
        const fresh = await api.listPartLines(projectId, documentId, partId);
        serverLines = new Map(fresh.map((line) => [line.id, line]));
      } catch {
        serverLines = null;
      }
      applyLocalLines(
        linesRef.current.map((line) => {
          if (!failed.has(line.id)) return line;
          const server = serverLines?.get(line.id);
          if (server) {
            const { points, baseline, source } = server;
            return { ...line, points, baseline, source };
          }
          const saved = moveSavedRef.current.get(line.id);
          return saved
            ? { ...line, ...saved.geometry, source: saved.source }
            : line;
        }),
      );
      for (const segmentId of failed) moveResyncRef.current.delete(segmentId);
      setLineError(layoutMutationMessage(firstError));
    } else if (moves.length > 0) {
      setLineError(null);
    }
    for (const move of queued) {
      const saved = moveSavedRef.current.get(move.segmentId);
      if (saved && --saved.pending === 0)
        moveSavedRef.current.delete(move.segmentId);
    }
    const saved = moves.filter((move) => !failed.has(move.segmentId));
    if (saved.length === 0) return;
    recordEdit({ kind: "move", moves: saved });
    notePartContentChanged();
  }

  async function deleteSelectedSegment() {
    if (!projectId || !documentId || !partId || !selectedSegmentId) return;
    if (
      !window.confirm(
        "Delete this Segment? Its geometry and pairing on this Page will be removed. Undo brings the Segment back, but its text will not come back.",
      )
    ) {
      return;
    }
    const deletedId = selectedSegmentId;
    const deletedLine = linesRef.current.find((line) => line.id === deletedId);
    if (!deletedLine) return;
    applyLocalLines(linesRef.current.filter((line) => line.id !== deletedId));
    setSelectedSegmentId(null);
    const deleted = await trackPendingWrite(
      (async (): Promise<boolean> => {
        try {
          await api.deletePartLine(projectId, documentId, partId, deletedId);
        } catch (err) {
          // Re-insert only the segment whose delete failed, into the segments as they
          // are now, so a concurrent edit to another segment is not rolled back too.
          applyLocalLines(mergeSavedLine(linesRef.current, deletedLine));
          setLineError(layoutMutationMessage(err));
          return false;
        }
        recordEdit({ kind: "delete", line: deletedLine });
        notePartContentChanged();
        setLineError(null);
        return true;
      })(),
    );
    if (!deleted) return;
    await syncServerOrders();
    await refreshPairing(projectId, documentId, partId);
  }

  async function replayEdit(direction: "undo" | "redo") {
    if (!projectId || !documentId || !partId) return;
    // A move still saving has not reached the stack yet: undo it, not the
    // edit before it.
    await moveQueueRef.current;
    let edit: Awaited<ReturnType<typeof undo.replay>>;
    try {
      edit = await undo.replay(direction);
      if (!edit) return;
      if (isRegionEdit(edit)) {
        await reloadAfterRegionWrite(projectId, documentId, partId);
      }
    } catch (err) {
      setLineError(layoutMutationMessage(err));
      return;
    }
    notePartContentChanged();
    setLineError(null);
    if (isRegionEdit(edit)) return;
    if (
      edit.kind !== "points" &&
      edit.kind !== "move" &&
      edit.kind !== "text" &&
      edit.kind !== "baseline"
    ) {
      await syncServerOrders();
    }
    await refreshPairing(projectId, documentId, partId);
  }

  return {
    selectedLineId: baseline.selectedLineId,
    setSelectedLineId: baseline.setSelectedLineId,
    selectedLineSnapshot: baseline.selectedLineSnapshot,
    setSelectedLineSnapshot: baseline.setSelectedLineSnapshot,
    saveMessage: baseline.saveMessage,
    setSaveMessage: baseline.setSaveMessage,
    mutationError: baseline.mutationError,
    segmenting: autoSegment.segmenting,
    segmentMessage: autoSegment.segmentMessage,
    moveSelectedBaseline: baseline.moveSelectedBaseline,
    saveSelectedLine: baseline.saveSelectedLine,
    resetSelectedLine: baseline.resetSelectedLine,
    replaceWithManualLine,
    updateSegmentPoints,
    moveSegments,
    deleteSelectedSegment,
    undoEdit: () => replayEdit("undo"),
    redoEdit: () => replayEdit("redo"),
    recordEdit,
    recordRegionEdit: recordEdit,
    clearEditStacks: undo.clearEditStacks,
    trackPendingWrite,
    canUndo: undo.canUndo,
    canRedo: undo.canRedo,
    editUndoRevision: undo.editUndoRevision,
    recordedEditRevision: undo.recordedEditRevision,
    runAutoSegment: autoSegment.runAutoSegment,
  };
}
