import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { UNDO_OFFER_MS, useEditUndoOffer } from "./useEditUndoOffer";

const createPartHistorySnapshot = vi.fn();
const restorePartHistorySnapshot = vi.fn();
const getPagePairing = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    createPartHistorySnapshot: (...args: unknown[]) =>
      createPartHistorySnapshot(...args),
    restorePartHistorySnapshot: (...args: unknown[]) =>
      restorePartHistorySnapshot(...args),
    getPagePairing: (...args: unknown[]) => getPagePairing(...args),
  },
}));

vi.mock("../../../api/resources", () => ({
  invalidateAfter: { partContentChanged: vi.fn() },
}));

function setup(editRevision = 0) {
  const setLines = vi.fn();
  const onError = vi.fn();
  const onRestored = vi.fn();
  const view = renderHook(
    ({ revision }) =>
      useEditUndoOffer({
        projectId: "project-1",
        documentId: "document-1",
        partId: "part-1",
        setLines,
        setTextLines: vi.fn(),
        setPairingProgress: vi.fn(),
        editRevision: revision,
        onError,
        onRestored,
      }),
    { initialProps: { revision: editRevision } },
  );
  return { ...view, setLines, onError, onRestored };
}

describe("useEditUndoOffer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    createPartHistorySnapshot.mockResolvedValue({ id: "snap-1" });
    restorePartHistorySnapshot.mockResolvedValue([{ id: "a", order: 0 }]);
    getPagePairing.mockResolvedValue({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 1, percent: 0 },
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("answers the snapshot id, or null with an error when it fails", async () => {
    const view = setup();
    await expect(view.result.current.takeUndoPoint()).resolves.toBe("snap-1");

    createPartHistorySnapshot.mockRejectedValueOnce(new Error("down"));
    await expect(view.result.current.takeUndoPoint()).resolves.toBeNull();
    expect(view.onError).toHaveBeenCalledWith(
      expect.stringMatching(/^Could not save an undo point/),
    );
  });

  it("restores the offered snapshot and replaces the lines", async () => {
    const view = setup();
    act(() => view.result.current.offerUndo("snap-1", "Deleted 2 segments."));
    expect(view.result.current.offer?.text).toBe("Deleted 2 segments.");

    await act(async () => {
      await view.result.current.undo();
    });

    expect(restorePartHistorySnapshot).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "snap-1",
    );
    expect(view.setLines).toHaveBeenCalledWith([{ id: "a", order: 0 }]);
    expect(view.onRestored).toHaveBeenCalledTimes(1);
    expect(view.result.current.offer).toBeNull();
  });

  it("goes after the timeout and with a newer recorded edit", () => {
    vi.useFakeTimers();
    const view = setup();
    act(() => view.result.current.offerUndo("snap-1", "Merged 2 segments."));
    act(() => vi.advanceTimersByTime(UNDO_OFFER_MS - 1));
    expect(view.result.current.offer).not.toBeNull();
    act(() => vi.advanceTimersByTime(1));
    expect(view.result.current.offer).toBeNull();

    act(() => view.result.current.offerUndo("snap-2", "Split line 3."));
    view.rerender({ revision: 1 });
    expect(view.result.current.offer).toBeNull();
  });
});
