/**
 * Project tags (ADR 0015): the project's structure and text vocabulary, and
 * the routes that put a structure tag on a region or a line. Inline text
 * spans travel with the Ground truth text save (`updateGroundTruthLineText`).
 */
import { apiRequest } from "./http";
import { partPath } from "./paths";
import type {
  BlockResponse,
  LineResponse,
  ProjectTagCreateRequest,
  ProjectTagPatchRequest,
  ProjectTagResponse,
} from "./types";

function tagsPath(projectId: string): string {
  return `/projects/${encodeURIComponent(projectId)}/tags`;
}

export const tagsApi = {
  /** Seeds the default vocabulary on the first call for a project. */
  listProjectTags: (projectId: string) =>
    apiRequest<ProjectTagResponse[]>(tagsPath(projectId)),

  /** 201 with a new tag, or 200 with the tag the name canonicalizes to. */
  createProjectTag: (projectId: string, body: ProjectTagCreateRequest) =>
    apiRequest<ProjectTagResponse>(tagsPath(projectId), {
      method: "POST",
      body,
    }),

  patchProjectTag: (
    projectId: string,
    tagId: string,
    body: ProjectTagPatchRequest,
  ) =>
    apiRequest<ProjectTagResponse>(
      `${tagsPath(projectId)}/${encodeURIComponent(tagId)}`,
      { method: "PATCH", body },
    ),

  /** 409 while the tag is in use, unless `cascade` removes every use too. */
  deleteProjectTag: (projectId: string, tagId: string, cascade = false) =>
    apiRequest<void>(
      `${tagsPath(projectId)}/${encodeURIComponent(tagId)}?cascade=${cascade}`,
      { method: "DELETE" },
    ),

  setBlockTag: (
    projectId: string,
    documentId: string,
    partId: string,
    blockId: string,
    tagId: string | null,
  ) =>
    apiRequest<BlockResponse>(
      `${partPath(projectId, documentId, partId)}/blocks/${encodeURIComponent(blockId)}/tag`,
      { method: "PUT", body: { tag_id: tagId } },
    ),

  setLineTag: (
    projectId: string,
    documentId: string,
    partId: string,
    lineId: string,
    tagId: string | null,
  ) =>
    apiRequest<LineResponse>(
      `${partPath(projectId, documentId, partId)}/lines/${encodeURIComponent(lineId)}/tag`,
      { method: "PUT", body: { tag_id: tagId } },
    ),
};
