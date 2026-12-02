import { useCallback, useState } from "react";

import { api, type LineResponse } from "../../../api/client";
import { MAX_GROUP_SEGMENTS } from "../segmentSelection";
import { layoutMutationMessage } from "./editorHookTypes";
import {
  replaceLinesAndRefreshPairing,
  usePageRequestGuard,
} from "./pageRequestGuard";

type UseSegmentGroupDeleteArgs = {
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
  onDeleted: (deletedIds: string[]) => void;
  onError: (message: string | null) => void;
};

/**
 * Deleting a group of segments in one request. No confirm and no undo entry,
 * for the merge's reason (see useSegmentMerge): replaying many deletions one
 * press at a time would bring lines back with new ids and no pairings. The
 * single-segment delete keeps its confirm and its undo.
 */
export function useSegmentGroupDelete({
  projectId,
  documentId,
  partId,
  setLines,
  setTextLines,
  setPairingProgress,
  onDeleted,
  onError,
}: UseSegmentGroupDeleteArgs) {
  const [deleting, setDeleting] = useState(false);
  const { begin } = usePageRequestGuard(projectId, documentId, partId);

  const deleteSegments = useCallback(
    async (lineIds: string[]): Promise<boolean> => {
      if (!projectId || !documentId || !partId) return false;
      if (lineIds.length === 0) return false;
      if (lineIds.length > MAX_GROUP_SEGMENTS) {
        onError(
          `Deleting is limited to ${MAX_GROUP_SEGMENTS} segments at a time.`,
        );
        return false;
      }
      const stillOnPage = begin();
      setDeleting(true);
      try {
        const lines = await api.deletePartLines(
          projectId,
          documentId,
          partId,
          lineIds,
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
            onDeleted(lineIds);
          },
        });
      } catch (err) {
        if (stillOnPage())
          onError(layoutMutationMessage(err, "Delete failed."));
        return false;
      } finally {
        setDeleting(false);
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
      onDeleted,
      onError,
    ],
  );

  return { deleting, deleteSegments };
}
