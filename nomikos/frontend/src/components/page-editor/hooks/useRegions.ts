import {
  useCallback,
  useEffect,
  useState,
  type Dispatch,
  type SetStateAction,
} from "react";
import {
  api,
  type LinePoint,
  type LineResponse,
  type PartLayoutResponse,
} from "../../../api/client";
import { ApiError } from "../../../api/errors";
import { invalidateAfter } from "../../../api/resources";
import { toast } from "../../ui/toast";
import type { RegionEdit } from "./useLayoutMutations";

type RegionsInput = {
  projectId: string | undefined;
  documentId: string | undefined;
  partId: string | undefined;
  layout: PartLayoutResponse;
  setLayout: Dispatch<SetStateAction<PartLayoutResponse>>;
  lines: LineResponse[];
  setLines: Dispatch<SetStateAction<LineResponse[]>>;
  /** Puts a region create or delete on the editor's undo stack. */
  onRecordEdit?: (edit: RegionEdit) => void;
  /** Tracks in-flight region writes so immediate Cmd/Ctrl+Z waits for them. */
  trackPendingWrite?: <T>(promise: Promise<T>) => Promise<T>;
};

function regionErrorMessage(error: unknown): string {
  if (error instanceof ApiError && error.status === 403) {
    return "Only project members can edit regions.";
  }
  return error instanceof Error ? error.message : "Region update failed.";
}

/**
 * Regions (ADR 0011): draw, name, delete, and move Segments between them.
 *
 * Every one of these writes renumbers the Page on the server (Segments are
 * numbered region by region), so each is followed by a reload of the layout
 * and the Segments rather than a local patch: the server's order is the one
 * the transcript and the exports show.
 */
export function useRegions({
  projectId,
  documentId,
  partId,
  layout,
  setLayout,
  lines,
  setLines,
  onRecordEdit,
  trackPendingWrite,
}: RegionsInput) {
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [regionError, setRegionError] = useState<string | null>(null);

  useEffect(() => {
    setSelectedRegionId(null);
    setRegionError(null);
  }, [projectId, documentId, partId]);

  const reload = useCallback(async () => {
    if (!projectId || !documentId || !partId) return;
    const [nextLayout, nextLines] = await Promise.all([
      api.getPartLayout(projectId, documentId, partId),
      api.listPartLines(projectId, documentId, partId),
    ]);
    setLayout(nextLayout);
    setLines(nextLines);
    invalidateAfter.partContentChanged(projectId, documentId);
  }, [projectId, documentId, partId, setLayout, setLines]);

  const run = useCallback(
    async (write: () => Promise<unknown>): Promise<boolean> => {
      setRegionError(null);
      try {
        await write();
        await reload();
        return true;
      } catch (error) {
        const message = regionErrorMessage(error);
        // The panel shows it only while a region or Segment is selected, which
        // a first draw never is, so the toast is what makes a failure visible.
        setRegionError(message);
        toast.error(message);
        return false;
      }
    },
    [reload],
  );

  /**
   * Draw a region; the Segments inside it that have no region join it. No
   * `order`: the server ranks it by where it sits on the Page.
   */
  const createRegion = useCallback(
    async (box: LinePoint[]) => {
      if (!projectId || !documentId || !partId) return;
      let createdId: string | null = null;
      const work = run(async () => {
        const created = await api.createPartBlock(
          projectId,
          documentId,
          partId,
          { box: { points: box }, assign_contained: true },
        );
        createdId = created.id;
        onRecordEdit?.({
          kind: "region-create",
          region: { id: created.id, box: created.box, label: null },
        });
      });
      const ok = await (trackPendingWrite ? trackPendingWrite(work) : work);
      if (ok) setSelectedRegionId(createdId);
    },
    [projectId, documentId, partId, run, onRecordEdit, trackPendingWrite],
  );

  const renameRegion = useCallback(
    async (regionId: string, label: string) => {
      if (!projectId || !documentId || !partId) return;
      const next = label.trim();
      const current = layout.blocks.find((block) => block.id === regionId);
      if ((current?.label ?? "") === next) return;
      await run(() =>
        api.patchPartBlock(projectId, documentId, partId, regionId, {
          label: next || null,
        }),
      );
    },
    [projectId, documentId, partId, layout.blocks, run],
  );

  const deleteRegion = useCallback(
    async (regionId: string) => {
      if (!projectId || !documentId || !partId) return;
      const region = layout.blocks.find((block) => block.id === regionId);
      const lineIds = lines
        .filter((line) => line.block_id === regionId)
        .map((line) => line.id);
      if (
        lineIds.length > 0 &&
        !window.confirm(
          `Delete this region? Its ${lineIds.length} segment${lineIds.length === 1 ? "" : "s"} stay on the page and lose their region.`,
        )
      ) {
        return;
      }
      const work = run(async () => {
        await api.deletePartBlock(projectId, documentId, partId, regionId);
        if (region?.box) {
          onRecordEdit?.({
            kind: "region-delete",
            region: {
              id: region.id,
              box: region.box,
              label: region.label ?? null,
              tagId: region.tag_id ?? null,
            },
            lineIds,
          });
        }
      });
      const ok = await (trackPendingWrite ? trackPendingWrite(work) : work);
      if (ok) setSelectedRegionId(null);
    },
    [
      projectId,
      documentId,
      partId,
      layout.blocks,
      lines,
      run,
      onRecordEdit,
      trackPendingWrite,
    ],
  );

  /**
   * Put a structure tag on a region, or clear it with null. Shown at once;
   * the old tag comes back when the server refuses. No reload: a tag does
   * not renumber the Page.
   */
  const setRegionTag = useCallback(
    async (regionId: string, tagId: string | null) => {
      if (!projectId || !documentId || !partId) return;
      const previous =
        layout.blocks.find((block) => block.id === regionId)?.tag_id ?? null;
      if (previous === tagId) return;
      const withTag = (value: string | null) =>
        setLayout((current) => ({
          ...current,
          blocks: current.blocks.map((block) =>
            block.id === regionId ? { ...block, tag_id: value } : block,
          ),
        }));
      setRegionError(null);
      withTag(tagId);
      try {
        await api.setBlockTag(projectId, documentId, partId, regionId, tagId);
      } catch (error) {
        withTag(previous);
        const message = regionErrorMessage(error);
        setRegionError(message);
        toast.error(message);
      }
    },
    [projectId, documentId, partId, layout.blocks, setLayout],
  );

  /**
   * Pin a transcription model to a region, or clear it with null so the
   * region inherits the page/project default. No reload: changing a region's
   * model does not renumber the Page.
   */
  const setRegionModel = useCallback(
    async (regionId: string, modelId: string | null) => {
      if (!projectId || !documentId || !partId) return;
      const previous =
        layout.blocks.find((block) => block.id === regionId)
          ?.transcribe_model_id ?? null;
      if (previous === modelId) return;
      const withModel = (value: string | null) =>
        setLayout((current) => ({
          ...current,
          blocks: current.blocks.map((block) =>
            block.id === regionId
              ? { ...block, transcribe_model_id: value }
              : block,
          ),
        }));
      setRegionError(null);
      withModel(modelId);
      try {
        await api.patchPartBlock(projectId, documentId, partId, regionId, {
          transcribe_model_id: modelId,
        });
      } catch (error) {
        withModel(previous);
        const message = regionErrorMessage(error);
        setRegionError(message);
        toast.error(message);
      }
    },
    [projectId, documentId, partId, layout.blocks, setLayout],
  );

  /** Move one Segment into a region, or out of every region with null. */
  const assignSegmentToRegion = useCallback(
    async (segmentId: string, regionId: string | null) => {
      if (!projectId || !documentId || !partId) return;
      await run(() =>
        api.patchPartLine(projectId, documentId, partId, segmentId, {
          block_id: regionId,
        }),
      );
    },
    [projectId, documentId, partId, run],
  );

  return {
    selectedRegionId,
    setSelectedRegionId,
    regionError,
    createRegion,
    renameRegion,
    deleteRegion,
    assignSegmentToRegion,
    setRegionTag,
    setRegionModel,
  };
}
