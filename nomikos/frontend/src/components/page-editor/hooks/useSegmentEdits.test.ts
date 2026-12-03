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

function setup(
  selectedSegmentIds: string[] = [],
  commitLineText = vi.fn(() => Promise.resolve()),
) {
  const selectMergedSurvivor = vi.fn();
  const setLineError = vi.fn();
  const view = renderHook(() =>
    useSegmentEdits({
      projectId: "project-1",
      documentId: "document-1",
      partId: "part-1",
      lines: LINES,
      setLines: vi.fn(),
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      setLineError,
      pairing: {
        commitLineText,
        selectMergedSurvivor,
        selectedSegmentIds,
        selectedSegmentId: selectedSegmentIds[0] ?? null,
      } as never,
      onLinesReplaced: vi.fn(),
      editRevision: 0,
    }),
  );
  return { ...view, selectMergedSurvivor, setLineError, commitLineText };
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

    it.each([
      [
        "previous Ground truth, current model-only",
        { groundTruth: true, text: "abc", layerId: null },
        { groundTruth: false, text: " model ", layerId: "m1" },
        "b",
      ],
      [
        "previous model-only, current Ground truth",
        { groundTruth: false, text: "model", layerId: "m1" },
        { groundTruth: true, text: "abc", layerId: null },
        "a",
      ],
    ])(
      "%s: saves the model-only line's shown text first, unapproved",
      async (_name, previous, current, savedId) => {
        const calls: string[] = [];
        const commitLineText = vi.fn(async (id: string) => {
          calls.push(`save ${id}`);
        });
        api.mergePartLines.mockImplementation(async () => {
          calls.push("merge");
          return [line("a", 0), line("c", 1)];
        });
        const view = setup([], commitLineText);

        await act(async () => {
          await view.result.current.joinWithPrevious("b", {
            previous,
            current,
          });
        });

        expect(calls).toEqual([`save ${savedId}`, "merge"]);
        // previousText "" and no model layer id: a plain save, no approval.
        expect(commitLineText).toHaveBeenCalledWith(savedId, "model", "");
      },
    );

    it.each([
      [true, true],
      [false, false],
    ])(
      "saves nothing first when Ground truth is %s and %s (one layer)",
      async (previousTruth, currentTruth) => {
        api.mergePartLines.mockResolvedValue([line("a", 0), line("c", 1)]);
        const view = setup();

        await act(async () => {
          await view.result.current.joinWithPrevious("b", {
            previous: {
              groundTruth: previousTruth,
              text: "abc",
              layerId: previousTruth ? null : "m1",
            },
            current: {
              groundTruth: currentTruth,
              text: "def",
              layerId: currentTruth ? null : "m1",
            },
          });
        });

        expect(view.commitLineText).not.toHaveBeenCalled();
        expect(api.mergePartLines).toHaveBeenCalledTimes(1);
      },
    );

    it("saves both model-only lines first when they show different layers", async () => {
      const calls: string[] = [];
      const commitLineText = vi.fn(async (id: string, text: string) => {
        calls.push(`save ${id} ${text}`);
      });
      api.mergePartLines.mockImplementation(async () => {
        calls.push("merge");
        return [line("a", 0), line("c", 1)];
      });
      const view = setup([], commitLineText);

      await act(async () => {
        await view.result.current.joinWithPrevious("b", {
          previous: { groundTruth: false, text: "one ", layerId: "m1" },
          current: { groundTruth: false, text: "two", layerId: "m2" },
        });
      });

      expect(calls).toEqual(["save a one", "save b two", "merge"]);
      expect(commitLineText).toHaveBeenCalledWith("a", "one", "");
      expect(commitLineText).toHaveBeenCalledWith("b", "two", "");
    });

    it("saves nothing first for two model-only lines on one layer", async () => {
      api.mergePartLines.mockResolvedValue([line("a", 0), line("c", 1)]);
      const view = setup();

      await act(async () => {
        await view.result.current.joinWithPrevious("b", {
          previous: { groundTruth: false, text: "one", layerId: "m1" },
          current: { groundTruth: false, text: "two", layerId: "m1" },
        });
      });

      expect(view.commitLineText).not.toHaveBeenCalled();
      expect(api.mergePartLines).toHaveBeenCalledTimes(1);
    });

    it("does not merge when the model-only line could not be saved", async () => {
      const commitLineText = vi.fn(() => Promise.reject(new Error("offline")));
      const view = setup([], commitLineText);

      let survivor: string | null = "unset";
      await act(async () => {
        survivor = await view.result.current.joinWithPrevious("b", {
          previous: { groundTruth: true, text: "abc", layerId: null },
          current: { groundTruth: false, text: "model", layerId: "m1" },
        });
      });

      expect(survivor).toBeNull();
      expect(api.mergePartLines).not.toHaveBeenCalled();
      expect(view.setLineError).toHaveBeenCalledWith(
        expect.stringContaining("Line 2 was not saved"),
      );
    });
  });
});
