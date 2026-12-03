import { useCallback, useRef } from "react";

import { api, type LineResponse } from "../../../api/client";
import { invalidateAfter } from "../../../api/resources";

/**
 * The page a request was sent for. A whole-list answer that lands after the
 * reviewer paged on belongs to a page no longer on screen; applying it would
 * paint its lines over the new page.
 */
export function usePageRequestGuard(
  projectId: string | undefined,
  documentId: string | undefined,
  partId: string | undefined,
) {
  const pageKey = `${projectId}/${documentId}/${partId}`;
  const pageKeyRef = useRef(pageKey);
  pageKeyRef.current = pageKey;
  /** Call before the request; the returned check says "still on that page". */
  const begin = useCallback(() => {
    const requestedFor = pageKeyRef.current;
    return () => pageKeyRef.current === requestedFor;
  }, []);
  return { pageKey, begin };
}

type ReplaceLinesInput = {
  projectId: string;
  documentId: string;
  partId: string;
  lines: LineResponse[];
  stillOnPage: () => boolean;
  setLines: (lines: LineResponse[]) => void;
  setTextLines: (
    textLines: { order: number; text: string; paired_line_id: string | null }[],
  ) => void;
  setPairingProgress: (progress: {
    paired_lines: number;
    total_lines: number;
    percent: number;
  }) => void;
  /** Runs once the new list is on screen, before the pairing read. */
  afterApply?: () => void;
};

/**
 * Apply a whole-list answer (merge, split, bulk delete) and re-read the
 * pairing it changed. The write committed whatever page is on screen now, so
 * cached document views are invalidated either way.
 */
export async function replaceLinesAndRefreshPairing({
  projectId,
  documentId,
  partId,
  lines,
  stillOnPage,
  setLines,
  setTextLines,
  setPairingProgress,
  afterApply,
}: ReplaceLinesInput): Promise<boolean> {
  invalidateAfter.partContentChanged(projectId, documentId);
  if (!stillOnPage()) return false;
  setLines(lines);
  afterApply?.();
  try {
    const pairing = await api.getPagePairing(projectId, documentId, partId);
    if (!stillOnPage()) return true;
    setTextLines(pairing.text_lines);
    setPairingProgress(pairing.pairing_progress);
  } catch {
    // The write landed; a stale pairing column is not a failed write.
  }
  return true;
}
