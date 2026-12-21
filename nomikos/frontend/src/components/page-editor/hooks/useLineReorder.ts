import { useCallback, useRef, useState } from "react";

import { api, type LineResponse } from "../../../api/client";
import { applyLineOrder, type CanvasEdit } from "../editUndo";
import { segmentsInNumberOrder } from "../segmentNumbering";
import { layoutMutationMessage } from "./editorHookTypes";
import { usePageRequestGuard } from "./pageRequestGuard";

export type LineReorderEdit = Extract<CanvasEdit, { kind: "reorder" }>;

/**
 * Return a copy of ``ids`` with the item at ``fromIndex`` moved to ``toIndex``.
 * Returns the original array reference when the move is a no-op or out of range.
 */
export function reorderLineIds(
  ids: readonly string[],
  fromIndex: number,
  toIndex: number,
): string[] {
  if (
    fromIndex < 0 ||
    fromIndex >= ids.length ||
    toIndex < 0 ||
    toIndex >= ids.length ||
    fromIndex === toIndex
  ) {
    return ids as string[];
  }
  const next = [...ids];
  const [moved] = next.splice(fromIndex, 1);
  next.splice(toIndex, 0, moved);
  return next;
}

/**
 * Return a copy of ``ids`` with ``lineId`` moved one slot up or down, or the
 * original array when it is already at the boundary or not found.
 */
export function moveLineId(
  ids: readonly string[],
  lineId: string,
  direction: "up" | "down",
): string[] {
  const fromIndex = ids.indexOf(lineId);
  if (fromIndex < 0) return ids as string[];
  const toIndex = direction === "up" ? fromIndex - 1 : fromIndex + 1;
  return reorderLineIds(ids, fromIndex, toIndex);
}

type UseLineReorderInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  lines: LineResponse[];
  setLines: (lines: LineResponse[]) => void;
  onError?: (message: string | null) => void;
  /** Push the reorder onto the shared canvas undo stack for Ctrl+Z / Cmd+Z. */
  onRecordEdit?: (edit: LineReorderEdit) => void;
  /** Track in-flight reorder so immediate Cmd+Z waits for it to record. */
  trackPendingWrite?: <T>(promise: Promise<T>) => Promise<T>;
  /** Called once the server confirms the new order (e.g. cache invalidation). */
  onReordered?: (lines: LineResponse[]) => void;
};

/**
 * Optimistic line reordering with API persistence, rollback on failure,
 * page-turn guarding, and integration with the shared canvas Undo/Redo stack.
 */
export function useLineReorder({
  projectId,
  documentId,
  partId,
  lines,
  setLines,
  onError,
  onRecordEdit,
  trackPendingWrite,
  onReordered,
}: UseLineReorderInput) {
  const [reordering, setReordering] = useState(false);
  const { begin } = usePageRequestGuard(projectId, documentId, partId);
  const linesRef = useRef(lines);
  linesRef.current = lines;
  const queueRef = useRef<Promise<unknown>>(Promise.resolve());

  const reorderLines = useCallback(
    (nextOrderedIds: readonly string[]): Promise<boolean> => {
      const run = queueRef.current
        .catch(() => undefined)
        .then(async (): Promise<boolean> => {
          if (!projectId || !documentId || !partId) return false;
          const previous = segmentsInNumberOrder(linesRef.current);
          const beforeIds = previous.map((line) => line.id);
          if (
            nextOrderedIds.length !== beforeIds.length ||
            nextOrderedIds.every((id, index) => id === beforeIds[index])
          ) {
            return false;
          }

          const stillOnPage = begin();
          const optimistic = applyLineOrder(previous, nextOrderedIds);
          linesRef.current = optimistic;
          setLines(optimistic);
          setReordering(true);

          try {
            const saved = await api.reorderPartLines(
              projectId,
              documentId,
              partId,
              [...nextOrderedIds],
            );
            if (!stillOnPage()) return false;
            linesRef.current = saved;
            setLines(saved);
            onError?.(null);
            const afterIds = segmentsInNumberOrder(saved).map(
              (line) => line.id,
            );
            onRecordEdit?.({
              kind: "reorder",
              before: beforeIds,
              after: afterIds,
            });
            onReordered?.(saved);
            return true;
          } catch (err) {
            if (stillOnPage()) {
              linesRef.current = previous;
              setLines(previous);
              onError?.(layoutMutationMessage(err, "Failed to reorder lines."));
            }
            return false;
          } finally {
            if (stillOnPage()) setReordering(false);
          }
        });
      queueRef.current = run;
      return trackPendingWrite ? trackPendingWrite(run) : run;
    },
    [
      projectId,
      documentId,
      partId,
      begin,
      setLines,
      onError,
      onRecordEdit,
      trackPendingWrite,
      onReordered,
    ],
  );

  const moveLine = useCallback(
    (lineId: string, direction: "up" | "down"): Promise<boolean> => {
      const currentIds = segmentsInNumberOrder(linesRef.current).map(
        (line) => line.id,
      );
      const nextIds = moveLineId(currentIds, lineId, direction);
      if (nextIds === currentIds) return Promise.resolve(false);
      return reorderLines(nextIds);
    },
    [reorderLines],
  );

  const moveLineToIndex = useCallback(
    (lineId: string, targetIndex: number): Promise<boolean> => {
      const currentIds = segmentsInNumberOrder(linesRef.current).map(
        (line) => line.id,
      );
      const fromIndex = currentIds.indexOf(lineId);
      const nextIds = reorderLineIds(currentIds, fromIndex, targetIndex);
      if (nextIds === currentIds) return Promise.resolve(false);
      return reorderLines(nextIds);
    },
    [reorderLines],
  );

  return {
    reordering,
    reorderLines,
    moveLine,
    moveLineToIndex,
  };
}
