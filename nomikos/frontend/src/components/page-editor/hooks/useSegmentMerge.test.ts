/**
 * The merge action: the ids go out, the whole list comes back, and the page
 * it was asked for is the only one it may paint.
 */
import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../../../api/errors";
import { useSegmentMerge } from "./useSegmentMerge";

const mergePartLines = vi.fn();
const getPagePairing = vi.fn();
const partContentChanged = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    mergePartLines: (...args: unknown[]) => mergePartLines(...args),
    getPagePairing: (...args: unknown[]) => getPagePairing(...args),
  },
}));

vi.mock("../../../api/resources", () => ({
  invalidateAfter: {
    partContentChanged: (...args: unknown[]) => partContentChanged(...args),
  },
}));

const FIRST = "11111111-1111-4111-8111-111111111111";
const SECOND = "22222222-2222-4222-8222-222222222222";

function line(id: string) {
  return { id, order: 0 } as never;
}

function setup() {
  const setLines = vi.fn();
  const setTextLines = vi.fn();
  const setPairingProgress = vi.fn();
  const onMerged = vi.fn();
  const view = renderHook(
    ({ partId }: { partId: string }) =>
      useSegmentMerge({
        projectId: "project-1",
        documentId: "document-1",
        partId,
        setLines,
        setTextLines,
        setPairingProgress,
        onMerged,
      }),
    { initialProps: { partId: "part-1" } },
  );
  return { ...view, setLines, setTextLines, setPairingProgress, onMerged };
}

describe("useSegmentMerge", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mergePartLines.mockResolvedValue([line(FIRST)]);
    getPagePairing.mockResolvedValue({
      text_lines: [{ order: 0, text: "alpha", paired_line_id: FIRST }],
      pairing_progress: { paired_lines: 1, total_lines: 1, percent: 100 },
    });
  });

  it("sends the chosen ids and replaces the canvas with the answer", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.mergeSegments([FIRST, SECOND]);
    });

    expect(mergePartLines).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      [FIRST, SECOND],
    );
    expect(view.setLines).toHaveBeenCalledWith([line(FIRST)]);
    expect(view.onMerged).toHaveBeenCalledWith(
      line(FIRST),
      [FIRST, SECOND],
      null,
    );
  });

  it("re-reads the pairing, because the merge released the deleted lines'", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.mergeSegments([FIRST, SECOND]);
    });

    expect(getPagePairing).toHaveBeenCalled();
    expect(view.setTextLines).toHaveBeenCalled();
    expect(view.setPairingProgress).toHaveBeenCalled();
  });

  it("refuses a group of one without asking the server", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.mergeSegments([FIRST]);
    });

    expect(mergePartLines).not.toHaveBeenCalled();
    expect(view.result.current.mergeError).toMatch(/at least two/i);
  });

  it("refuses more than the cap without asking the server", async () => {
    const view = setup();
    const tooMany = Array.from({ length: 21 }, (_, index) => `line-${index}`);

    await act(async () => {
      await view.result.current.mergeSegments(tooMany);
    });

    expect(mergePartLines).not.toHaveBeenCalled();
    expect(view.result.current.mergeError).toMatch(/20 segments/);
  });

  it("reports an ordinary refusal as a message and keeps the canvas", async () => {
    mergePartLines.mockRejectedValueOnce(new ApiError("Nope", 403));
    const view = setup();

    await act(async () => {
      await view.result.current.mergeSegments([FIRST, SECOND]);
    });

    expect(view.result.current.mergeError).toMatch(/project members/i);
    expect(view.setLines).not.toHaveBeenCalled();
  });

  it("ignores a refusal that arrives after the reviewer paged on", async () => {
    let refuse: (error: unknown) => void = () => undefined;
    mergePartLines.mockReturnValueOnce(
      new Promise((_resolve, reject) => {
        refuse = reject;
      }),
    );
    const view = setup();

    let pending: Promise<void> = Promise.resolve();
    act(() => {
      pending = view.result.current.mergeSegments([FIRST, SECOND]);
    });
    view.rerender({ partId: "part-2" });
    await act(async () => {
      refuse(new ApiError("Nope", 422));
      await pending;
    });

    expect(view.result.current.mergeError).toBeNull();
  });

  it("does not paint an old page's merged lines over the new page", async () => {
    let answer: (lines: unknown) => void = () => undefined;
    mergePartLines.mockReturnValueOnce(
      new Promise((resolve) => {
        answer = resolve;
      }),
    );
    const view = setup();

    let pending: Promise<void> = Promise.resolve();
    act(() => {
      pending = view.result.current.mergeSegments([FIRST, SECOND]);
    });
    view.rerender({ partId: "part-2" });
    await act(async () => {
      answer([line(FIRST)]);
      await pending;
    });

    expect(view.setLines).not.toHaveBeenCalled();
    expect(view.onMerged).not.toHaveBeenCalled();
  });
});
