/**
 * The whole-list edits as the page sees them: the Undo line's wording, and
 * Backspace-join naming the right pair in reading order.
 */
import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../../api/client";
import { useSegmentEdits } from "./useSegmentEdits";

const api = vi.hoisted(() => ({
  mergePartLines: vi.fn(),
  splitPartLine: vi.fn(),
  deletePartLines: vi.fn(),
  getPagePairing: vi.fn(),
  createPartHistorySnapshot: vi.fn(),
  restorePartHistorySnapshot: vi.fn(),
}));

vi.mock("../../../api/client", () => ({ api }));
vi.mock("../../../api/resources", () => ({
  invalidateAfter: { partContentChanged: vi.fn() },
}));

function line(id: string, order: number): LineResponse {
  return { id, order } as LineResponse;
}

// Listed out of reading order on purpose: "previous" follows ``order``.
const LINES = [line("c", 2), line("a", 0), line("b", 1)];

function setup(selectedSegmentIds: string[] = []) {
  const selectMergedSurvivor = vi.fn();
  const view = renderHook(() =>
    useSegmentEdits({
      projectId: "project-1",
      documentId: "document-1",
      partId: "part-1",
      lines: LINES,
      setLines: vi.fn(),
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      setLineError: vi.fn(),
      pairing: {
        selectMergedSurvivor,
        selectedSegmentIds,
        selectedSegmentId: selectedSegmentIds[0] ?? null,
      } as never,
      onLinesReplaced: vi.fn(),
      editRevision: 0,
    }),
  );
  return { ...view, selectMergedSurvivor };
}

describe("useSegmentEdits", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.createPartHistorySnapshot.mockResolvedValue({ id: "snap-1" });
    api.getPagePairing.mockResolvedValue({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 0, percent: 0 },
    });
  });

  describe("the Undo line", () => {
    it("says how many lines a merge joined", async () => {
      api.mergePartLines.mockResolvedValue([line("a", 0)]);
      const view = setup(["c", "a", "b"]);

      await act(async () => {
        view.result.current.mergeSelected();
      });

      await vi.waitFor(() =>
        expect(view.result.current.undoOffer.offer?.text).toBe(
          "Merged 3 lines",
        ),
      );
    });

    it("says how many lines a group delete removed", async () => {
      api.deletePartLines.mockResolvedValue([line("c", 0)]);
      const view = setup(["a", "b"]);

      await act(async () => {
        view.result.current.deleteSelectedGroup();
      });

      await vi.waitFor(() =>
        expect(view.result.current.undoOffer.offer?.text).toBe(
          "Deleted 2 lines",
        ),
      );
    });

    it("names the line a split cut", async () => {
      api.splitPartLine.mockResolvedValue([...LINES, line("d", 3)]);
      const view = setup();

      await act(async () => {
        await view.result.current.splitAtCaret("a", 2, "abcd");
      });

      // "a" is listed second, so it is line 2 of the list the hook was given.
      expect(view.result.current.undoOffer.offer?.text).toBe("Split line 2");
    });
  });

  describe("joinWithPrevious", () => {
    it("merges the line into the one before it in reading order", async () => {
      api.mergePartLines.mockResolvedValue([line("a", 0), line("c", 1)]);
      const view = setup();

      let survivor: string | null = null;
      await act(async () => {
        survivor = await view.result.current.joinWithPrevious("b");
      });

      expect(api.mergePartLines).toHaveBeenCalledWith(
        "project-1",
        "document-1",
        "part-1",
        ["a", "b"],
      );
      expect(survivor).toBe("a");
      expect(view.selectMergedSurvivor).toHaveBeenCalledWith(line("a", 0));
      expect(view.result.current.undoOffer.offer?.text).toBe("Merged 2 lines");
    });

    it("does nothing on the first line", async () => {
      const view = setup();

      let survivor: string | null = "unset";
      await act(async () => {
        survivor = await view.result.current.joinWithPrevious("a");
      });

      expect(survivor).toBeNull();
      expect(api.mergePartLines).not.toHaveBeenCalled();
      expect(api.createPartHistorySnapshot).not.toHaveBeenCalled();
    });

    it("answers null when the merge fails", async () => {
      api.mergePartLines.mockRejectedValue(new Error("down"));
      const view = setup();

      let survivor: string | null = "unset";
      await act(async () => {
        survivor = await view.result.current.joinWithPrevious("c");
      });

      expect(api.mergePartLines).toHaveBeenCalledWith(
        "project-1",
        "document-1",
        "part-1",
        ["b", "c"],
      );
      expect(survivor).toBeNull();
    });
  });
});
