import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type RefObject,
} from "react";
import {
  api,
  type LayoutBlockResponse,
  type LineResponse,
} from "../../../api/client";
import type { JobCompletionEvent } from "../../../context/BackgroundJobsContext";
import {
  applyCanvasEdit,
  applyCanvasEditInverse,
  pushEditOntoStack,
  remapSegmentIdInCanvasEdit,
  type CanvasEdit,
  type SegmentMove,
} from "../editUndo";
import type { SetState } from "./editorHookTypes";

type Direction = "undo" | "redo";

/**
 * A region write on the same undo stack as the Segment edits (ADR 0011). The
 * id is the region as it exists now: undo and redo re-create it under a new
 * one and record that.
 */
type RegionBox = NonNullable<LayoutBlockResponse["box"]>;

export type RegionEdit =
  | {
      kind: "region-create";
      region: {
        id: string;
        box: RegionBox;
        label: string | null;
      };
    }
  | {
      kind: "region-delete";
      region: {
        id: string;
        box: RegionBox;
        label: string | null;
        /** Its structure tag (ADR 0015), put back with it when still in use. */
        tagId?: string | null;
      };
      /** The Segments it held, moved back into it when the delete is undone. */
      lineIds: string[];
    };

export type UndoEntry = CanvasEdit | RegionEdit;

export function isRegionEdit(entry: UndoEntry): entry is RegionEdit {
  return entry.kind === "region-create" || entry.kind === "region-delete";
}

function remapSegmentIdInEntry(
  entry: UndoEntry,
  oldId: string,
  newId: string,
): UndoEntry {
  if (oldId === newId) return entry;
  if (isRegionEdit(entry)) {
    if (entry.kind === "region-delete" && entry.lineIds.includes(oldId)) {
      return {
        ...entry,
        lineIds: entry.lineIds.map((id) => (id === oldId ? newId : id)),
      };
    }
    return entry;
  }
  return remapSegmentIdInCanvasEdit(entry, oldId, newId);
}

function pushEntry(stack: UndoEntry[], entry: UndoEntry): UndoEntry[] {
  return pushEditOntoStack(stack as CanvasEdit[], entry as CanvasEdit);
}

/**
 * The region a restored Segment goes back into, when that region still
 * exists; otherwise nothing, and the server files it by where it sits.
 */
function regionOf(
  line: { block_id?: string | null },
  blocks: LayoutBlockResponse[],
) {
  const blockId = line.block_id;
  return blockId && blocks.some((block) => block.id === blockId)
    ? { block_id: blockId }
    : {};
}

/** The Segment a replay takes off the page: undoing a create, redoing a delete. */
function removedSegmentId(
  edit: CanvasEdit,
  direction: Direction,
): string | null {
  if (
    edit.kind === "points" ||
    edit.kind === "move" ||
    edit.kind === "reorder" ||
    edit.kind === "text" ||
    edit.kind === "baseline"
  ) {
    return null;
  }
  return (edit.kind === "create") === (direction === "undo")
    ? edit.line.id
    : null;
}

type CanvasUndoInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  linesRef: RefObject<LineResponse[]>;
  applyLocalLines: (lines: LineResponse[]) => void;
  /** The page's regions now, so a restored Segment can go back into its own. */
  blocks: LayoutBlockResponse[];
  selectedSegmentId: string | null;
  setSelectedSegmentId: SetState<string | null>;
  subscribeToJobCompletion?: (
    listener: (event: JobCompletionEvent) => void,
  ) => () => void;
  /**
   * Whether a tag id is still in the project's vocabulary. A restore leaves
   * out a tag deleted since the entry was recorded instead of sending it.
   */
  isLiveTag?: (tagId: string) => boolean;
  /** Called after a text edit is undone or redone so drafts/focus can sync. */
  onTextReplayed?: (
    edit: Extract<CanvasEdit, { kind: "text" }>,
    direction: Direction,
  ) => void;
};

/** The tag a replay may send back: recorded, and still in the vocabulary. */
function liveTag(
  tagId: string | null | undefined,
  isLiveTag: ((tagId: string) => boolean) | undefined,
): string | null {
  return tagId && (isLiveTag?.(tagId) ?? true) ? tagId : null;
}

type ReplayContext = {
  projectId: string;
  documentId: string;
  partId: string;
  previous: LineResponse[];
  applyLocalLines: (lines: LineResponse[]) => void;
  blocks: LayoutBlockResponse[];
  isLiveTag?: (tagId: string) => boolean;
};

/**
 * Writes one stack entry to the server in `direction` and shows it locally.
 * Returns the entry that goes onto the opposite stack: a re-created segment
 * comes back with a new id, so the entry names the line the server holds now.
 */
async function replayEdit(
  edit: CanvasEdit,
  direction: Direction,
  context: ReplayContext,
): Promise<CanvasEdit> {
  const { projectId, documentId, partId, previous, applyLocalLines, blocks } =
    context;
  const apply = direction === "undo" ? applyCanvasEditInverse : applyCanvasEdit;
  if (edit.kind === "points") {
    applyLocalLines(apply(previous, edit));
    await api.patchPartLine(projectId, documentId, partId, edit.segmentId, {
      points: direction === "undo" ? edit.before : edit.after,
    });
    return edit;
  }
  if (edit.kind === "move") {
    applyLocalLines(apply(previous, edit));
    const side = direction === "undo" ? "before" : "after";
    const results = await Promise.allSettled(
      edit.moves.map((move) =>
        api.patchPartLine(projectId, documentId, partId, move.segmentId, {
          points: move[side].points,
          ...(move[side].baseline ? { baseline: move[side].baseline } : {}),
        }),
      ),
    );
    const rejected = results.findIndex(
      (result) => result.status === "rejected",
    );
    if (rejected >= 0) {
      throw new PartialMoveError(
        edit.moves.filter((_, index) => results[index].status === "fulfilled"),
        edit.moves.filter((_, index) => results[index].status === "rejected"),
        (results[rejected] as PromiseRejectedResult).reason,
      );
    }
    return edit;
  }
  if (edit.kind === "reorder") {
    const targetIds = direction === "undo" ? edit.before : edit.after;
    applyLocalLines(apply(previous, edit));
    const saved = await api.reorderPartLines(
      projectId,
      documentId,
      partId,
      targetIds,
    );
    applyLocalLines(saved);
    return edit;
  }
  if (edit.kind === "text") {
    const side = direction === "undo" ? "before" : "after";
    applyLocalLines(apply(previous, edit));
    for (const change of edit.changes) {
      const targetText =
        side === "before" ? change.beforeText : change.afterText;
      const targetTags =
        side === "before" ? change.beforeTags : change.afterTags;
      await api.updateGroundTruthLineText(
        projectId,
        documentId,
        edit.transcriptionId,
        change.lineId,
        {
          text: targetText,
          ...(targetTags !== undefined ? { text_tags: targetTags } : {}),
        },
      );
    }
    return edit;
  }
  if (edit.kind === "baseline") {
    const target = direction === "undo" ? edit.before : edit.after;
    applyLocalLines(apply(previous, edit));
    await api.updateLineGeometry(projectId, documentId, partId, edit.lineId, {
      baseline: target.baseline,
      mask: target.mask,
    });
    return edit;
  }
  // Undoing a create and redoing a delete both remove the line.
  const removes = (edit.kind === "create") === (direction === "undo");
  if (removes) {
    applyLocalLines(apply(previous, edit));
    await api.deletePartLine(projectId, documentId, partId, edit.line.id);
    return edit;
  }
  const created = await api.createPartLine(projectId, documentId, partId, {
    order: edit.line.order,
    kind: edit.line.kind,
    points: edit.line.points,
    ...regionOf(edit.line, blocks),
  });
  const tagId = liveTag(edit.line.tag_id, context.isLiveTag);
  if (tagId) {
    await api.setLineTag(projectId, documentId, partId, created.id, tagId);
  }
  const saved = tagId ? { ...created, tag_id: tagId } : created;
  const restored: CanvasEdit = { kind: edit.kind, line: saved };
  applyLocalLines(apply(previous, restored));
  return restored;
}

/**
 * A group move replay where some boxes were written and some were not. The
 * replay splits the entry so history matches what the server holds.
 */
class PartialMoveError extends Error {
  constructor(
    readonly done: SegmentMove[],
    readonly failed: SegmentMove[],
    readonly reason: unknown,
  ) {
    super("Some segments could not be moved.");
  }
}

/**
 * Take back (or redo) a region write. Undo of a create and redo of a delete
 * remove the region; the other two draw it again with the same box and
 * label, and undo of a delete puts its recorded Segments back into it.
 */
async function replayRegionEdit(
  edit: RegionEdit,
  direction: Direction,
  context: ReplayContext,
): Promise<RegionEdit> {
  const { projectId, documentId, partId, previous } = context;
  const removes = (edit.kind === "region-create") === (direction === "undo");
  if (removes) {
    await api.deletePartBlock(projectId, documentId, partId, edit.region.id);
    return edit;
  }
  const created = await api.createPartBlock(projectId, documentId, partId, {
    box: edit.region.box,
    label: edit.region.label,
    assign_contained: edit.kind === "region-create",
  });
  const region = { ...edit.region, id: created.id };
  if (edit.kind === "region-create") return { ...edit, region };
  const tagId = liveTag(edit.region.tagId, context.isLiveTag);
  if (tagId) {
    await api.setBlockTag(projectId, documentId, partId, created.id, tagId);
  }
  const present = new Set(previous.map((line) => line.id));
  for (const lineId of edit.lineIds) {
    if (!present.has(lineId)) continue;
    await api.patchPartLine(projectId, documentId, partId, lineId, {
      block_id: created.id,
    });
  }
  return { ...edit, region: { ...region, tagId } };
}

/**
 * The canvas undo and redo stacks, and the server writes that replay them.
 *
 * A finished job replaces this page's Segments wherever the refresh comes
 * from. The background refresh in `usePageEditorData` reaches the same lines
 * from a sibling hook, so an undo left over from before a segmentation that
 * finished while the tab was in the background would name a line id the
 * refresh has already replaced. Listening to the completion directly keeps the
 * stacks the responsibility of the hook that owns them.
 */
export function useCanvasUndo({
  projectId,
  documentId,
  partId,
  linesRef,
  applyLocalLines,
  blocks,
  selectedSegmentId,
  setSelectedSegmentId,
  subscribeToJobCompletion,
  isLiveTag,
  onTextReplayed,
}: CanvasUndoInput) {
  const undoStackRef = useRef<UndoEntry[]>([]);
  const redoStackRef = useRef<UndoEntry[]>([]);
  const replayQueueRef = useRef<Promise<unknown>>(Promise.resolve());
  const pendingWritesRef = useRef<Set<Promise<unknown>>>(new Set());
  const [editUndoRevision, setEditUndoRevision] = useState(0);
  const [recordedEditRevision, setRecordedEditRevision] = useState(0);

  const trackPendingWrite = useCallback(
    <T>(promise: Promise<T>): Promise<T> => {
      const tracked = promise
        .catch(() => undefined)
        .finally(() => {
          pendingWritesRef.current.delete(tracked);
        });
      pendingWritesRef.current.add(tracked);
      return promise;
    },
    [],
  );

  const clearEditStacks = useCallback(() => {
    undoStackRef.current = [];
    redoStackRef.current = [];
    setEditUndoRevision((value) => value + 1);
  }, []);

  useEffect(() => {
    clearEditStacks();
  }, [projectId, documentId, partId, clearEditStacks]);

  useEffect(() => {
    if (!partId || !subscribeToJobCompletion) return;
    return subscribeToJobCompletion((event) => {
      if (event.documentPartId !== partId) return;
      // Only a segmentation that finished replaces the Segments, and with them
      // the line ids an undo entry names. Transcription patches text onto
      // lines that are already there, and a run that failed changed nothing at
      // all; clearing the stacks for either would throw away a geometry edit
      // the researcher can still legitimately take back.
      if (event.kind !== "segmentation" || event.status !== "done") return;
      clearEditStacks();
    });
  }, [partId, subscribeToJobCompletion, clearEditStacks]);

  const recordEdit = useCallback((edit: UndoEntry) => {
    undoStackRef.current = pushEntry(undoStackRef.current, edit);
    redoStackRef.current = [];
    setEditUndoRevision((value) => value + 1);
    setRecordedEditRevision((value) => value + 1);
  }, []);

  /**
   * Pops one entry, writes it, and moves it to the other stack. Serialized
   * through a queue so rapid Ctrl+Z / Cmd+Z presses execute strictly in order
   * without racing on ``linesRef`` or server ids. Resolves the entry it
   * replayed once the server took the write, or null when there was none; a
   * failed write is put back and the page shows the segments as they were
   * before the replay.
   */
  function replay(direction: Direction): Promise<UndoEntry | null> {
    const run = replayQueueRef.current
      .catch(() => undefined)
      .then(() => replayOnce(direction));
    replayQueueRef.current = run;
    return run;
  }

  async function replayOnce(direction: Direction): Promise<UndoEntry | null> {
    // Wait for any in-flight mutation (create, vertex edit, move, delete,
    // reorder, baseline save, text commit) to finish and push its entry so an
    // immediate Cmd+Z undoes that edit instead of the one before it.
    while (pendingWritesRef.current.size > 0) {
      await Promise.allSettled([...pendingWritesRef.current]);
    }
    const [from, to] =
      direction === "undo"
        ? [undoStackRef, redoStackRef]
        : [redoStackRef, undoStackRef];
    const edit = from.current.pop();
    if (!edit) return null;
    if (!projectId || !documentId || !partId) {
      from.current.push(edit);
      return null;
    }
    const previous = linesRef.current;
    const context = {
      projectId,
      documentId,
      partId,
      previous,
      applyLocalLines,
      blocks,
      isLiveTag,
    };
    try {
      if (isRegionEdit(edit)) {
        const done = await replayRegionEdit(edit, direction, context);
        to.current = pushEntry(to.current, done);
        return edit;
      }
      const done = await replayEdit(edit, direction, context);
      // Re-creating a segment on undo(delete) or redo(create) mints a new
      // server id; remap every reference on both stacks so earlier edits on
      // the same line do not 404.
      if (
        (edit.kind === "delete" || edit.kind === "create") &&
        (done.kind === "delete" || done.kind === "create") &&
        done.line.id !== edit.line.id
      ) {
        const oldId = edit.line.id;
        const newId = done.line.id;
        undoStackRef.current = undoStackRef.current.map((entry) =>
          remapSegmentIdInEntry(entry, oldId, newId),
        );
        redoStackRef.current = redoStackRef.current.map((entry) =>
          remapSegmentIdInEntry(entry, oldId, newId),
        );
      }
      const removed = removedSegmentId(edit, direction);
      if (removed !== null && removed === selectedSegmentId) {
        setSelectedSegmentId(null);
      }
      if (done.kind === "text") {
        onTextReplayed?.(done, direction);
      }
      to.current = pushEntry(to.current, done);
      return done;
    } catch (err) {
      if (err instanceof PartialMoveError) {
        // The written boxes stay where the replay put them and move to the
        // other stack; only the failed ones go back, on screen and in history.
        if (err.done.length > 0) {
          to.current = pushEntry(to.current, { kind: "move", moves: err.done });
        }
        from.current = pushEntry(from.current, {
          kind: "move",
          moves: err.failed,
        });
        const failedIds = new Set(err.failed.map((move) => move.segmentId));
        const before = new Map(previous.map((line) => [line.id, line]));
        applyLocalLines(
          linesRef.current.map((line) =>
            failedIds.has(line.id) ? (before.get(line.id) ?? line) : line,
          ),
        );
        throw err.reason;
      }
      from.current = pushEntry(from.current, edit);
      applyLocalLines(previous);
      throw err;
    } finally {
      setEditUndoRevision((value) => value + 1);
    }
  }

  return {
    recordEdit,
    clearEditStacks,
    trackPendingWrite,
    replay,
    canUndo: undoStackRef.current.length > 0,
    canRedo: redoStackRef.current.length > 0,
    editUndoRevision,
    recordedEditRevision,
  };
}
