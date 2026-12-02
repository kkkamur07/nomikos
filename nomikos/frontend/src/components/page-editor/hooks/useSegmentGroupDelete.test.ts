import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useSegmentGroupDelete } from "./useSegmentGroupDelete";

const deletePartLines = vi.fn();
const getPagePairing = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    deletePartLines: (...args: unknown[]) => deletePartLines(...args),
    getPagePairing: (...args: unknown[]) => getPagePairing(...args),
  },
}));

vi.mock("../../../api/resources", () => ({
  invalidateAfter: { partContentChanged: vi.fn() },
}));

function setup() {
  const setLines = vi.fn();
  const onDeleted = vi.fn();
  const onError = vi.fn();
  const view = renderHook(() =>
    useSegmentGroupDelete({
      projectId: "project-1",
      documentId: "document-1",
      partId: "part-1",
      setLines,
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      onDeleted,
      onError,
    }),
  );
  return { ...view, setLines, onDeleted, onError };
}

describe("useSegmentGroupDelete", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    deletePartLines.mockResolvedValue([{ id: "c", order: 0 }]);
    getPagePairing.mockResolvedValue({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 1, percent: 0 },
    });
  });

  it("deletes the whole group in one request and takes the renumbered list", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.deleteSegments(["a", "b"]);
    });

    expect(deletePartLines).toHaveBeenCalledTimes(1);
    expect(deletePartLines).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      ["a", "b"],
    );
    expect(view.setLines).toHaveBeenCalledWith([{ id: "c", order: 0 }]);
    expect(view.onDeleted).toHaveBeenCalledWith(["a", "b"], null);
  });

  it("refuses more than the cap without asking the server", async () => {
    const view = setup();
    const tooMany = Array.from({ length: 501 }, (_, index) => `s${index}`);

    await act(async () => {
      await view.result.current.deleteSegments(tooMany);
    });

    expect(deletePartLines).not.toHaveBeenCalled();
    expect(view.onError).toHaveBeenCalledWith(expect.stringMatching(/500/));
  });
});
