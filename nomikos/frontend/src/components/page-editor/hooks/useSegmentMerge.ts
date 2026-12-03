import { useCallback, useEffect, useState } from "react";

import { api, type LineResponse } from "../../../api/client";
import { MAX_MERGE_SEGMENTS } from "../segmentSelection";
import { layoutMutationMessage } from "./editorHookTypes";
import {
  replaceLinesAndRefreshPairing,
  usePageRequestGuard,
} from "./pageRequestGuard";

/**
 * Merging the segments a human picked. The server unions the outlines and
 * joins the texts in reading order, so there is nothing to ask back.
 *
 * The route answers with the part's whole line list, because a merge renumbers
 * everything below it. So this replaces the canvas's segments rather than
 * reconciling them: there is no correct way to patch orders a client cannot
 * recompute.
 *
 * No undo entry, on purpose. The editor's undo stack holds one edit at a time,
 * and a merge is a geometry change plus several deletions at once. Replaying
 * those one press at a time would walk the page through states it was never
 * in, and re-created lines would come back with new ids and without their
 * pairings. Split and bulk delete stay off the stack for the same reason. Their
 * way back is the history snapshot taken just before (``takeUndoPoint``), which
 * useEditUndoOffer offers as a one-step Undo.
 */

type UseSegmentMergeArgs = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  setLines: (lines: LineResponse[]) => void;
  setTextLines: (
    textLines: { order: number; text: string; paired_line_id: string | null }[],
  ) => void;
  setPairingProgress: (progress: {
    paired_lines: number;
    total_lines: number;
    percent: number;
  }) => void;
  /**
   * Called once the merge has committed, with the surviving line as the server
   * returned it (its text is the joined text) and the ids that were merged, so
   * any local drafts of them can be dropped.
   */
  onMerged: (
    survivor: LineResponse | null,
    mergedIds: string[],
    undoPointId: string | null,
  ) => void;
  /**
   * Saves an undo point before the write and answers its id, or null when it
   * could not, in which case nothing is written.
   */
  takeUndoPoint?: () => Promise<string | null>;
};

export function useSegmentMerge({
  projectId,
  documentId,
  partId,
  setLines,
  setTextLines,
  setPairingProgress,
  onMerged,
  takeUndoPoint,
}: UseSegmentMergeArgs) {
  const [merging, setMerging] = useState(false);
  const [mergeError, setMergeError] = useState<string | null>(null);
  const { pageKey, begin } = usePageRequestGuard(projectId, documentId, partId);
  useEffect(() => {
    setMergeError(null);
  }, [pageKey]);

  /**
   * Resolves the surviving line once the merge is on screen, or null when
   * nothing was merged (refused, failed, or the page changed meanwhile).
   */
  const mergeSegments = useCallback(
    async (lineIds: string[]): Promise<LineResponse | null> => {
      if (!projectId || !documentId || !partId) return null;
      if (lineIds.length < 2) {
        setMergeError("Select at least two segments to merge.");
        return null;
      }
      if (lineIds.length > MAX_MERGE_SEGMENTS) {
        setMergeError(
          `Merging is limited to ${MAX_MERGE_SEGMENTS} segments at a time.`,
        );
        return null;
      }
      const stillOnPage = begin();
      setMerging(true);
      setMergeError(null);
      try {
        const undoPointId = takeUndoPoint ? await takeUndoPoint() : null;
        if (takeUndoPoint && undoPointId === null) return null;
        const lines = await api.mergePartLines(
          projectId,
          documentId,
          partId,
          lineIds,
        );
        const survivor =
          lines.find((line) => lineIds.includes(line.id)) ?? null;
        const applied = await replaceLinesAndRefreshPairing({
          projectId,
          documentId,
          partId,
          lines,
          stillOnPage,
          setLines,
          setTextLines,
          setPairingProgress,
          afterApply: () => onMerged(survivor, lineIds, undoPointId),
        });
        return applied ? survivor : null;
      } catch (err) {
        if (stillOnPage()) {
          setMergeError(layoutMutationMessage(err, "Merge failed."));
        }
        return null;
      } finally {
        setMerging(false);
      }
    },
    [
      projectId,
      documentId,
      partId,
      begin,
      setLines,
      setTextLines,
      setPairingProgress,
      onMerged,
      takeUndoPoint,
    ],
  );

  return { merging, mergeError, setMergeError, mergeSegments };
}
