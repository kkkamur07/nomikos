/**
 * Undoing a delete puts the region's or Segment's tag back (ADR 0015), unless
 * that tag left the project's vocabulary since: then it is left out rather
 * than sent, since the server would refuse it and the whole undo would fail.
 */
import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useLayoutMutations } from "./useLayoutMutations";
import { useRegions } from "./useRegions";

const createPartBlock = vi.fn();
const deletePartBlock = vi.fn();
const createPartLine = vi.fn();
const deletePartLine = vi.fn();
const patchPartLine = vi.fn();
const getPartLayout = vi.fn();
const listPartLines = vi.fn();
const getPagePairing = vi.fn();
const setBlockTag = vi.fn();
const setLineTag = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    createPartBlock: (...args: unknown[]) => createPartBlock(...args),
    deletePartBlock: (...args: unknown[]) => deletePartBlock(...args),
    createPartLine: (...args: unknown[]) => createPartLine(...args),
    deletePartLine: (...args: unknown[]) => deletePartLine(...args),
    patchPartLine: (...args: unknown[]) => patchPartLine(...args),
    getPartLayout: (...args: unknown[]) => getPartLayout(...args),
    listPartLines: (...args: unknown[]) => listPartLines(...args),
    getPagePairing: (...args: unknown[]) => getPagePairing(...args),
    setBlockTag: (...args: unknown[]) => setBlockTag(...args),
    setLineTag: (...args: unknown[]) => setLineTag(...args),
  },
}));

vi.mock("../../ui/toast", () => ({
  toast: { error: vi.fn(), success: vi.fn() },
}));

const IDS = {
  projectId: "project-1",
  documentId: "document-1",
  partId: "part-1",
};
const BOX = {
  points: [
    [0, 0],
    [100, 0],
    [100, 100],
    [0, 100],
  ],
};

function segment(id: string, tagId: string | null = null) {
  return {
    id,
    order: 0,
    block_id: null,
    kind: "rectangle",
    points: [
      [0, 0],
      [10, 0],
      [10, 5],
    ],
    source: "manual",
    manual_geometry: true,
    line_transcriptions: [],
    tag_id: tagId,
  };
}

function render(live: boolean, blocks: object[], lines: object[]) {
  const isLiveTag = vi.fn(() => live);
  const { result } = renderHook(() => {
    const layout = { blocks, lines: [] } as never;
    const mutations = useLayoutMutations({
      ...IDS,
      layout,
      setLayout: vi.fn(),
      lines: lines as never,
      setLines: vi.fn(),
      setLineError: vi.fn(),
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      setPairingError: vi.fn(),
      selectedSegmentId: "a",
      setSelectedSegmentId: vi.fn(),
      setApprovedTextDraft: vi.fn(),
      onDrawComplete: vi.fn(),
      setSubmissionRefusal: vi.fn(),
      trackJobAndWait: vi.fn(),
      isLiveTag,
    } as never);
    const regions = useRegions({
      ...IDS,
      layout,
      setLayout: vi.fn(),
      lines: lines as never,
      setLines: vi.fn(),
      onRecordEdit: mutations.recordRegionEdit,
    });
    return { mutations, regions };
  });
  return { hook: () => result.current, isLiveTag };
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.spyOn(window, "confirm").mockReturnValue(true);
  getPartLayout.mockResolvedValue({ blocks: [], lines: [] });
  listPartLines.mockResolvedValue([segment("a2")]);
  getPagePairing.mockResolvedValue({
    text_lines: [],
    pairing_progress: { paired_lines: 0, total_lines: 0, percent: 0 },
  });
  deletePartBlock.mockResolvedValue(undefined);
  deletePartLine.mockResolvedValue(undefined);
  createPartBlock.mockResolvedValue({ id: "region-2", box: BOX });
  createPartLine.mockResolvedValue(segment("a2"));
  setBlockTag.mockResolvedValue({});
  setLineTag.mockResolvedValue({});
});

async function deleteRegionThenUndo(live: boolean) {
  const { hook, isLiveTag } = render(
    live,
    [{ id: "region-1", box: BOX, label: null, tag_id: "tag-heading" }],
    [],
  );
  await act(async () => {
    await hook().regions.deleteRegion("region-1");
  });
  await act(async () => {
    await hook().mutations.undoEdit();
  });
  return isLiveTag;
}

async function deleteSegmentThenUndo(live: boolean) {
  const { hook, isLiveTag } = render(live, [], [segment("a", "tag-catch")]);
  await act(async () => {
    await hook().mutations.deleteSelectedSegment();
  });
  await act(async () => {
    await hook().mutations.undoEdit();
  });
  return isLiveTag;
}

describe("undo of a region delete", () => {
  it("puts the region's tag back on the re-created region", async () => {
    const isLiveTag = await deleteRegionThenUndo(true);
    expect(isLiveTag).toHaveBeenCalledWith("tag-heading");
    expect(setBlockTag).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "region-2",
      "tag-heading",
    );
  });

  it("leaves out a tag deleted since, and still restores the region", async () => {
    await deleteRegionThenUndo(false);
    expect(createPartBlock).toHaveBeenCalledTimes(1);
    expect(setBlockTag).not.toHaveBeenCalled();
  });
});

describe("undo of a Segment delete", () => {
  it("puts the Segment's tag back on the re-created line", async () => {
    await deleteSegmentThenUndo(true);
    expect(setLineTag).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "a2",
      "tag-catch",
    );
  });

  it("leaves out a tag deleted since, and still restores the line", async () => {
    await deleteSegmentThenUndo(false);
    expect(createPartLine).toHaveBeenCalledTimes(1);
    expect(setLineTag).not.toHaveBeenCalled();
  });
});
