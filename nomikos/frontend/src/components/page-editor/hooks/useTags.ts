import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type LineResponse,
  type PartLayoutResponse,
  type ProjectTagResponse,
} from "../../../api/client";
import { toast } from "../../ui/toast";
import { exactTagMatch, type TagKind } from "../tags";

export type ProjectTag = ProjectTagResponse;

export type TagsState = {
  /** False outside a page editor that loads tags: tag controls hide. */
  enabled: boolean;
  structure: ProjectTag[];
  text: ProjectTag[];
  byId: Map<string, ProjectTag>;
  /** Tags deleted in this session: spans still naming one are dropped. */
  deleted: ReadonlySet<string>;
  /**
   * The tag of this kind whose key `name` canonicalizes to, created on the
   * server when there is none yet. Null when the create failed (reported).
   */
  ensureTag: (kind: TagKind, name: string) => Promise<ProjectTag | null>;
  /** Renames a tag; throws the server's refusal (409, 422) for the caller. */
  renameTag: (tagId: string, name: string) => Promise<ProjectTag>;
  /**
   * Deletes a tag. Without `cascade` a tag in use is refused with a 409
   * (`TAG_IN_USE`, `usage_count`), thrown for the caller to confirm.
   */
  deleteTag: (tagId: string, options?: { cascade?: boolean }) => Promise<void>;
};

const NOTHING_DELETED: ReadonlySet<string> = new Set();

export const NO_TAGS: TagsState = {
  enabled: false,
  structure: [],
  text: [],
  byId: new Map(),
  deleted: NOTHING_DELETED,
  ensureTag: async () => null,
  renameTag: async () => {
    throw new Error("Tags are not available here.");
  },
  deleteTag: async () => {
    throw new Error("Tags are not available here.");
  },
};

function merged(current: ProjectTag[], tag: ProjectTag): ProjectTag[] {
  return current.some((existing) => existing.id === tag.id)
    ? current.map((existing) => (existing.id === tag.id ? tag : existing))
    : [...current, tag];
}

/** `spans` without those naming a deleted tag (the server would refuse them). */
export function withoutDeletedTags<T extends { tag_id: string }>(
  spans: T[] | undefined,
  deleted: ReadonlySet<string>,
): T[] | undefined {
  if (!spans || deleted.size === 0) return spans;
  const kept = spans.filter((span) => !deleted.has(span.tag_id));
  return kept.length === spans.length ? spans : kept;
}

/** The page's layout with `tagId` cleared from every region. */
export function layoutWithoutTag(
  layout: PartLayoutResponse,
  tagId: string,
): PartLayoutResponse {
  if (!layout.blocks.some((block) => block.tag_id === tagId)) return layout;
  return {
    ...layout,
    blocks: layout.blocks.map((block) =>
      block.tag_id === tagId ? { ...block, tag_id: null } : block,
    ),
  };
}

/** Segments with `tagId` cleared from their tag and Ground truth spans. */
export function linesWithoutTag(
  lines: LineResponse[],
  tagId: string,
): LineResponse[] {
  const spansNameIt = (line: LineResponse) =>
    line.line_transcriptions.some((row) =>
      row.text_tags?.some((span) => span.tag_id === tagId),
    );
  if (!lines.some((line) => line.tag_id === tagId || spansNameIt(line))) {
    return lines;
  }
  return lines.map((line) => {
    if (line.tag_id !== tagId && !spansNameIt(line)) return line;
    return {
      ...line,
      tag_id: line.tag_id === tagId ? null : line.tag_id,
      line_transcriptions: spansNameIt(line)
        ? line.line_transcriptions.map((row) =>
            row.text_tags
              ? {
                  ...row,
                  text_tags: row.text_tags.filter(
                    (span) => span.tag_id !== tagId,
                  ),
                }
              : row,
          )
        : line.line_transcriptions,
    };
  });
}

/**
 * The project's tag vocabulary, loaded once per project (the editor stays
 * mounted across page turns). The first list call seeds the defaults.
 * `onDeleted` runs after a delete lands, so the page can clear the tag from
 * its own regions, lines and spans (the server already did).
 */
export function useTags(
  projectId: string | undefined,
  onDeleted?: (tagId: string) => void,
): TagsState {
  const [tags, setTags] = useState<ProjectTag[]>([]);
  const [deleted, setDeleted] = useState<ReadonlySet<string>>(NOTHING_DELETED);
  const onDeletedRef = useRef(onDeleted);
  onDeletedRef.current = onDeleted;

  useEffect(() => {
    setTags([]);
    setDeleted(NOTHING_DELETED);
    if (!projectId) return;
    let cancelled = false;
    api.listProjectTags(projectId).then(
      (loaded) => {
        if (!cancelled) setTags(loaded);
      },
      () => {
        // Tags are an addition to the editor: without them it still works,
        // and the pickers simply offer nothing to pick.
      },
    );
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  const ensureTag = useCallback(
    async (kind: TagKind, name: string): Promise<ProjectTag | null> => {
      if (!projectId) return null;
      const local = exactTagMatch(
        tags.filter((tag) => tag.kind === kind),
        name,
      );
      if (local) return local;
      try {
        const created = await api.createProjectTag(projectId, {
          kind,
          name: name.trim(),
        });
        setTags((current) => merged(current, created));
        return created;
      } catch (error) {
        toast.error(
          error instanceof Error ? error.message : "Could not create the tag.",
        );
        return null;
      }
    },
    [projectId, tags],
  );

  const renameTag = useCallback(
    async (tagId: string, name: string): Promise<ProjectTag> => {
      if (!projectId) throw new Error("Tags are not available here.");
      const updated = await api.patchProjectTag(projectId, tagId, {
        name: name.trim(),
      });
      setTags((current) => merged(current, updated));
      return updated;
    },
    [projectId],
  );

  const deleteTag = useCallback(
    async (tagId: string, options?: { cascade?: boolean }): Promise<void> => {
      if (!projectId) throw new Error("Tags are not available here.");
      await api.deleteProjectTag(projectId, tagId, options?.cascade ?? false);
      setTags((current) => current.filter((tag) => tag.id !== tagId));
      setDeleted((current) => new Set(current).add(tagId));
      onDeletedRef.current?.(tagId);
    },
    [projectId],
  );

  return useMemo(
    () => ({
      enabled: Boolean(projectId),
      structure: tags.filter((tag) => tag.kind === "structure"),
      text: tags.filter((tag) => tag.kind === "text"),
      byId: new Map(tags.map((tag) => [tag.id, tag])),
      deleted,
      ensureTag,
      renameTag,
      deleteTag,
    }),
    [projectId, tags, deleted, ensureTag, renameTag, deleteTag],
  );
}
