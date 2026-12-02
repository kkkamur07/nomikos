import { useCallback, useEffect, useRef, useState } from "react";

import { api, type LineResponse } from "../../../api/client";
import { layoutMutationMessage } from "./editorHookTypes";
import {
  replaceLinesAndRefreshPairing,
  usePageRequestGuard,
} from "./pageRequestGuard";

/** How long the Undo line stays up after a whole-list edit. */
export const UNDO_OFFER_MS = 10_000;

export type UndoOffer = { snapshotId: string; text: string };

type UseEditUndoOfferArgs = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  setLines: (lines: LineResponse[]) => void;
  setTextLines: Parameters<
    typeof replaceLinesAndRefreshPairing
  >[0]["setTextLines"];
  setPairingProgress: Parameters<
    typeof replaceLinesAndRefreshPairing
  >[0]["setPairingProgress"];
  /** Bumps on every recorded canvas edit: a newer edit retires the offer. */
  editRevision: number;
  onError: (message: string | null) => void;
  /** The restore replaced the whole list: drop drafts and selection. */
  onRestored: (lines: LineResponse[]) => void;
};

/**
 * The way back from a merge, split or group delete. Before the write a history
 * snapshot is saved (``takeUndoPoint``); if that fails nothing is written.
 * After it, one status line offers Undo, which restores the snapshot. The
 * offer goes with the next recorded edit, a page turn, or after
 * ``UNDO_OFFER_MS``.
 */
export function useEditUndoOffer({
  projectId,
  documentId,
  partId,
  setLines,
  setTextLines,
  setPairingProgress,
  editRevision,
  onError,
  onRestored,
}: UseEditUndoOfferArgs) {
  const [offer, setOffer] = useState<UndoOffer | null>(null);
  const [undoing, setUndoing] = useState(false);
  const { pageKey, begin } = usePageRequestGuard(projectId, documentId, partId);
  const revisionAtOffer = useRef(editRevision);
  const latestRevision = useRef(editRevision);
  latestRevision.current = editRevision;

  const clear = useCallback(() => setOffer(null), []);

  useEffect(clear, [pageKey, clear]);
  useEffect(() => {
    if (editRevision !== revisionAtOffer.current) clear();
  }, [editRevision, clear]);
  useEffect(() => {
    if (!offer) return;
    const timer = window.setTimeout(clear, UNDO_OFFER_MS);
    return () => window.clearTimeout(timer);
  }, [offer, clear]);

  const takeUndoPoint = useCallback(async (): Promise<string | null> => {
    if (!projectId || !documentId || !partId) return null;
    try {
      const snapshot = await api.createPartHistorySnapshot(
        projectId,
        documentId,
        partId,
      );
      return snapshot.id;
    } catch (err) {
      onError(
        `Could not save an undo point, so nothing was changed. ${layoutMutationMessage(err, "")}`.trim(),
      );
      return null;
    }
  }, [projectId, documentId, partId, onError]);

  const offerUndo = useCallback((snapshotId: string | null, text: string) => {
    if (!snapshotId) return;
    revisionAtOffer.current = latestRevision.current;
    setOffer({ snapshotId, text });
  }, []);

  const undo = useCallback(async () => {
    if (!offer || !projectId || !documentId || !partId) return;
    const stillOnPage = begin();
    setOffer(null);
    setUndoing(true);
    try {
      const lines = await api.restorePartHistorySnapshot(
        projectId,
        documentId,
        partId,
        offer.snapshotId,
      );
      await replaceLinesAndRefreshPairing({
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
          onRestored(lines);
        },
      });
    } catch (err) {
      if (stillOnPage()) onError(layoutMutationMessage(err, "Undo failed."));
    } finally {
      setUndoing(false);
    }
  }, [
    offer,
    projectId,
    documentId,
    partId,
    begin,
    setLines,
    setTextLines,
    setPairingProgress,
    onError,
    onRestored,
  ]);

  return { offer, undoing, takeUndoPoint, offerUndo, undo, clear };
}
