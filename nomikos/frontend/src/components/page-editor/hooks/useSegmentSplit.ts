import { useCallback, useState } from "react";

import { api, type LineResponse } from "../../../api/client";
import type { LineSplitCut } from "../../../api/parts";
import { caretSplitsText } from "../pageEditorShortcuts";
import { layoutMutationMessage } from "./editorHookTypes";
import {
  replaceLinesAndRefreshPairing,
  usePageRequestGuard,
} from "./pageRequestGuard";

type UseSegmentSplitArgs = {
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
   * After the split lands: the first piece (it keeps the original id) as the
   * server returned it, so drafts of the old line can be replaced by its text.
   */
  onSplit: (
    firstPiece: LineResponse | null,
    splitLineId: string,
    undoPointId: string | null,
  ) => void;
  /**
   * Saves an undo point before the write and answers its id, or null when it
   * could not, in which case nothing is written.
   */
  takeUndoPoint?: () => Promise<string | null>;
  /** Where a refusal is shown; null clears it. */
  onError: (message: string | null) => void;
};

/**
 * Cutting one segment in two, from a caret in its text or a line drawn on the
 * canvas. Same shape as the merge: the server answers with the whole list, it
 * replaces the canvas, and there is no undo entry (see useSegmentMerge).
 */
export function useSegmentSplit({
  projectId,
  documentId,
  partId,
  setLines,
  setTextLines,
  setPairingProgress,
  onSplit,
  onError,
  takeUndoPoint,
}: UseSegmentSplitArgs) {
  const [splitting, setSplitting] = useState(false);
  const { begin } = usePageRequestGuard(projectId, documentId, partId);

  const splitLine = useCallback(
    async (lineId: string, cut: LineSplitCut): Promise<boolean> => {
      if (!projectId || !documentId || !partId) return false;
      if (
        cut.kind === "text_offset" &&
        typeof cut.text === "string" &&
        !caretSplitsText(cut.text, cut.offset, cut.offset)
      ) {
        return false;
      }
      const stillOnPage = begin();
      setSplitting(true);
      try {
        const undoPointId = takeUndoPoint ? await takeUndoPoint() : null;
        if (takeUndoPoint && undoPointId === null) return false;
        // The caret is a UTF-16 index; the server, like inline tags (ADR 0015),
        // counts code points, so a character outside the BMP is one, not two.
        const sent =
          cut.kind === "text_offset" && typeof cut.text === "string"
            ? {
                ...cut,
                offset: Array.from(cut.text.slice(0, cut.offset)).length,
              }
            : cut;
        const lines = await api.splitPartLine(
          projectId,
          documentId,
          partId,
          lineId,
          sent,
        );
        return await replaceLinesAndRefreshPairing({
          projectId,
          documentId,
          partId,
          lines,
          stillOnPage,
          setLines,
          setTextLines,
          setPairingProgress,
          afterApply: () => {
            onError(null);
            onSplit(
              lines.find((line) => line.id === lineId) ?? null,
              lineId,
              undoPointId,
            );
          },
        });
      } catch (err) {
        if (stillOnPage()) onError(layoutMutationMessage(err, "Split failed."));
        return false;
      } finally {
        setSplitting(false);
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
      onSplit,
      onError,
      takeUndoPoint,
    ],
  );

  return { splitting, splitLine };
}
