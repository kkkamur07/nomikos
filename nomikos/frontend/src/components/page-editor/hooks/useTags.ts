import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type ProjectTagResponse } from "../../../api/client";
import { toast } from "../../ui/toast";
import { exactTagMatch, type TagKind } from "../tags";

export type ProjectTag = ProjectTagResponse;

export type TagsState = {
  /** False outside a page editor that loads tags: tag controls hide. */
  enabled: boolean;
  structure: ProjectTag[];
  text: ProjectTag[];
  byId: Map<string, ProjectTag>;
  /**
   * The tag of this kind whose key `name` canonicalizes to, created on the
   * server when there is none yet. Null when the create failed (reported).
   */
  ensureTag: (kind: TagKind, name: string) => Promise<ProjectTag | null>;
};

export const NO_TAGS: TagsState = {
  enabled: false,
  structure: [],
  text: [],
  byId: new Map(),
  ensureTag: async () => null,
};

function merged(current: ProjectTag[], tag: ProjectTag): ProjectTag[] {
  return current.some((existing) => existing.id === tag.id)
    ? current.map((existing) => (existing.id === tag.id ? tag : existing))
    : [...current, tag];
}

/**
 * The project's tag vocabulary, loaded once per project (the editor stays
 * mounted across page turns). The first list call seeds the defaults.
 */
export function useTags(projectId: string | undefined): TagsState {
  const [tags, setTags] = useState<ProjectTag[]>([]);

  useEffect(() => {
    setTags([]);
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

  return useMemo(
    () => ({
      enabled: Boolean(projectId),
      structure: tags.filter((tag) => tag.kind === "structure"),
      text: tags.filter((tag) => tag.kind === "text"),
      byId: new Map(tags.map((tag) => [tag.id, tag])),
      ensureTag,
    }),
    [projectId, tags, ensureTag],
  );
}
