import { useCallback } from "react";

import type { LinePoint, LineResponse } from "../../../api/client";
import { useTranscriptDraftResets } from "../PageEditorTranscriptEditor";
import { joinSidesToSaveFirst, type JoinSides } from "../lineJoin";
import { segmentsInNumberOrder } from "../segmentNumbering";
import { inPageOrder } from "../segmentSelection";
import { layoutMutationMessage, type SetState } from "./editorHookTypes";
import type { usePairingState } from "./usePairingState";
import { useEditUndoOffer } from "./useEditUndoOffer";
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
  /** Clears stale pre-merge/split/group-delete entries from the canvas undo stack. */
  onClearEditStacks?: () => void;
  /** The canvas undo revision; a newer recorded edit retires the Undo offer. */
  editRevision: number;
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
  onClearEditStacks,
  editRevision,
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

  const undoOffer = useEditUndoOffer({
    ...page,
    editRevision,
    onError: setLineError,
    onRestored: (restored) => {
      selectMergedSurvivor(null);
      discardDrafts([
        ...lines.map((line) => line.id),
        ...restored.map((line) => line.id),
      ]);
      onLinesReplaced();
      onClearEditStacks?.();
    },
  });
  const { takeUndoPoint, offerUndo } = undoOffer;

  const merge = useSegmentMerge({
    ...page,
    takeUndoPoint,
    // The survivor stays selected so the strip shows the joined text.
    onMerged: (survivor, mergedIds, undoPointId) => {
      selectMergedSurvivor(survivor);
      discardDrafts(mergedIds);
      onLinesReplaced();
      onClearEditStacks?.();
      offerUndo(undoPointId, `Merged ${mergedIds.length} lines`);
    },
  });

  const split = useSegmentSplit({
    ...page,
    // The first piece keeps the id and stays selected.
    onSplit: (firstPiece, splitLineId, undoPointId) => {
      const number = lines.findIndex((line) => line.id === splitLineId) + 1;
      selectMergedSurvivor(firstPiece);
      discardDrafts([splitLineId]);
      onLinesReplaced();
      onClearEditStacks?.();
      offerUndo(
        undoPointId,
        number > 0 ? `Split line ${number}` : "Split the line",
      );
    },
    takeUndoPoint,
    onError: setLineError,
  });

  const groupDelete = useSegmentGroupDelete({
    ...page,
    onDeleted: (deletedIds, undoPointId) => {
      selectMergedSurvivor(null);
      discardDrafts(deletedIds);
      onLinesReplaced();
      onClearEditStacks?.();
      offerUndo(undoPointId, `Deleted ${deletedIds.length} lines`);
    },
    takeUndoPoint,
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

  // Backspace at the very start of a line's text: merge it into the line
  // before it in reading order, the order the transcript rows and the strip's
  // Previous button walk. The caller saves both drafts first; the server joins
  // the texts, so this only names the pair. ``sides`` says what each box
  // showed: a model-only line joined to a Ground truth one, or two model-only
  // lines on different layers, have their shown readings saved as Ground
  // truth first (the plain save a row's Cmd+Enter makes, not an approval),
  // or the joined row would show only one half (see joinSidesToSaveFirst).
  // Resolves the survivor's id, or null when nothing was merged.
  const { mergeSegments } = merge;
  const { commitLineText } = pairing;
  const joinWithPrevious = useCallback(
    async (lineId: string, sides?: JoinSides): Promise<string | null> => {
      const ordered = segmentsInNumberOrder(lines);
      const index = ordered.findIndex((line) => line.id === lineId);
      if (index <= 0) return null;
      const previousId = ordered[index - 1].id;
      const toSave = sides ? joinSidesToSaveFirst(sides) : [];
      for (const key of toSave) {
        const id = key === "previous" ? previousId : lineId;
        try {
          await commitLineText(id, sides?.[key].text.trim() ?? "", "");
        } catch (err) {
          const number = key === "previous" ? index : index + 1;
          setLineError(
            `Line ${number} was not saved, so the lines were not joined. ${layoutMutationMessage(err, "")}`.trim(),
          );
          return null;
        }
      }
      const survivor = await mergeSegments([previousId, lineId]);
      return survivor?.id ?? null;
    },
    [lines, mergeSegments, commitLineText, setLineError],
  );

  const cutSelected = (points: [LinePoint, LinePoint]) => {
    if (!selectedSegmentId) return;
    void splitLine(selectedSegmentId, { kind: "line", points });
  };

  return {
    undoOffer,
    merge,
    split,
    groupDelete,
    draftResets,
    mergeSelected,
    deleteSelectedGroup,
    splitAtCaret,
    joinWithPrevious,
    cutSelected,
  };
}
