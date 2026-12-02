import { useCallback } from "react";

import type { LinePoint, LineResponse } from "../../../api/client";
import { useTranscriptDraftResets } from "../PageEditorTranscriptEditor";
import { inPageOrder } from "../segmentSelection";
import type { SetState } from "./editorHookTypes";
import type { usePairingState } from "./usePairingState";
import { useSegmentGroupDelete } from "./useSegmentGroupDelete";
import { useSegmentMerge } from "./useSegmentMerge";
import { useSegmentSplit } from "./useSegmentSplit";

type SegmentEditsInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  lines: LineResponse[];
  setLines: (lines: LineResponse[]) => void;
  setTextLines: Parameters<typeof useSegmentMerge>[0]["setTextLines"];
  setPairingProgress: Parameters<
    typeof useSegmentMerge
  >[0]["setPairingProgress"];
  setLineError: SetState<string | null>;
  pairing: ReturnType<typeof usePairingState>;
  /** The line list was replaced: per-vertex selection no longer applies. */
  onLinesReplaced: () => void;
};

/**
 * The whole-list segment edits (merge, split, group delete) and what each
 * leaves selected. Lines the server rewrote lose their local drafts, in the
 * strip (the selected line's draft is read from the answer) and in the
 * transcript rows (``draftResets`` remounts them from the server's text).
 */
export function useSegmentEdits({
  projectId,
  documentId,
  partId,
  lines,
  setLines,
  setTextLines,
  setPairingProgress,
  setLineError,
  pairing,
  onLinesReplaced,
}: SegmentEditsInput) {
  const { draftResets, discardDrafts } = useTranscriptDraftResets();
  const { selectMergedSurvivor, selectedSegmentIds, selectedSegmentId } =
    pairing;
  const page = {
    projectId,
    documentId,
    partId,
    setLines,
    setTextLines,
    setPairingProgress,
  };

  const merge = useSegmentMerge({
    ...page,
    // The survivor stays selected so the strip shows the joined text.
    onMerged: (survivor, mergedIds) => {
      selectMergedSurvivor(survivor);
      discardDrafts(mergedIds);
      onLinesReplaced();
    },
  });

  const split = useSegmentSplit({
    ...page,
    // The first piece keeps the id and stays selected.
    onSplit: (firstPiece, splitLineId) => {
      selectMergedSurvivor(firstPiece);
      discardDrafts([splitLineId]);
      onLinesReplaced();
    },
    onError: setLineError,
  });

  const groupDelete = useSegmentGroupDelete({
    ...page,
    onDeleted: (deletedIds) => {
      selectMergedSurvivor(null);
      discardDrafts(deletedIds);
      onLinesReplaced();
    },
    onError: setLineError,
  });

  const groupInPageOrder = () =>
    inPageOrder(
      selectedSegmentIds,
      lines.map((line) => line.id),
    );

  const mergeSelected = () => {
    const group = groupInPageOrder();
    if (group.length >= 2) void merge.mergeSegments(group);
  };

  const deleteSelectedGroup = () => {
    const group = groupInPageOrder();
    if (group.length >= 2) void groupDelete.deleteSegments(group);
  };

  const { splitLine } = split;
  const splitAtCaret = useCallback(
    (lineId: string, offset: number, text: string) =>
      splitLine(lineId, { kind: "text_offset", offset, text }),
    [splitLine],
  );

  const cutSelected = (points: [LinePoint, LinePoint]) => {
    if (!selectedSegmentId) return;
    void splitLine(selectedSegmentId, { kind: "line", points });
  };

  return {
    merge,
    split,
    groupDelete,
    draftResets,
    mergeSelected,
    deleteSelectedGroup,
    splitAtCaret,
    cutSelected,
  };
}
