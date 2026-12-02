import { useCallback } from "react";
import { api, type LineResponse } from "../../../api/client";
import { errorMessage, type SetState } from "./editorHookTypes";

type LineTagInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  lines: LineResponse[];
  setLines: SetState<LineResponse[]>;
  setLineError: SetState<string | null>;
};

/**
 * Put a structure tag on a Segment, or clear it with null. Shown at once;
 * when the server refuses, the old tag comes back and the page alert says
 * why.
 */
export function useLineTag({
  projectId,
  documentId,
  partId,
  lines,
  setLines,
  setLineError,
}: LineTagInput) {
  return useCallback(
    async (lineId: string, tagId: string | null) => {
      if (!projectId || !documentId || !partId) return;
      const previous = lines.find((line) => line.id === lineId)?.tag_id ?? null;
      if (previous === tagId) return;
      const withTag = (from: string | null, to: string | null) =>
        setLines((current) =>
          current.map((line) =>
            line.id === lineId && (line.tag_id ?? null) === from
              ? { ...line, tag_id: to }
              : line,
          ),
        );
      withTag(previous, tagId);
      try {
        await api.setLineTag(projectId, documentId, partId, lineId, tagId);
      } catch (error) {
        withTag(tagId, previous);
        setLineError(errorMessage(error, "Could not tag the segment."));
      }
    },
    [projectId, documentId, partId, lines, setLines, setLineError],
  );
}
