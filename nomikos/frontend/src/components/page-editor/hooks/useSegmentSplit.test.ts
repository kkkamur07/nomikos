import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../../../api/errors";
import { caretSplitsText } from "../pageEditorShortcuts";
import { useSegmentSplit } from "./useSegmentSplit";

const splitPartLine = vi.fn();
const getPagePairing = vi.fn();
const partContentChanged = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    splitPartLine: (...args: unknown[]) => splitPartLine(...args),
    getPagePairing: (...args: unknown[]) => getPagePairing(...args),
  },
}));

vi.mock("../../../api/resources", () => ({
  invalidateAfter: {
    partContentChanged: (...args: unknown[]) => partContentChanged(...args),
  },
}));

function line(id: string, order: number) {
  return { id, order } as never;
}

function setup(takeUndoPoint?: () => Promise<string | null>) {
  const setLines = vi.fn();
  const setTextLines = vi.fn();
  const setPairingProgress = vi.fn();
  const onSplit = vi.fn();
  const onError = vi.fn();
  const view = renderHook(
    ({ partId }: { partId: string }) =>
      useSegmentSplit({
        projectId: "project-1",
        documentId: "document-1",
        partId,
        setLines,
        setTextLines,
        setPairingProgress,
        onSplit,
        onError,
        takeUndoPoint,
      }),
    { initialProps: { partId: "part-1" } },
  );
  return {
    ...view,
    setLines,
    setTextLines,
    setPairingProgress,
    onSplit,
    onError,
  };
}

describe("caretSplitsText", () => {
  it("only splits with a collapsed caret strictly inside the text", () => {
    expect(caretSplitsText("abcd", 2, 2)).toBe(true);
    expect(caretSplitsText("abcd", 0, 0)).toBe(false);
    expect(caretSplitsText("abcd", 4, 4)).toBe(false);
    expect(caretSplitsText("abcd", 1, 3)).toBe(false);
  });
});

describe("useSegmentSplit", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    splitPartLine.mockResolvedValue([line("a", 0), line("new", 1)]);
    getPagePairing.mockResolvedValue({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 2, percent: 0 },
    });
  });

  it("sends a caret cut with the editor's text and replaces the lines", async () => {
    const view = setup();

    let ok = false;
    await act(async () => {
      ok = await view.result.current.splitLine("a", {
        kind: "text_offset",
        offset: 3,
        text: "abc def",
      });
    });

    expect(ok).toBe(true);
    expect(splitPartLine).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "a",
      { kind: "text_offset", offset: 3, text: "abc def" },
    );
    expect(view.setLines).toHaveBeenCalledWith([line("a", 0), line("new", 1)]);
    expect(view.onSplit).toHaveBeenCalledWith(line("a", 0), "a", null);
    expect(partContentChanged).toHaveBeenCalledWith("project-1", "document-1");
    expect(getPagePairing).toHaveBeenCalled();
    expect(view.setPairingProgress).toHaveBeenCalled();
  });

  it("sends the caret in code points, as the server and inline tags count", async () => {
    const view = setup();
    // "𝔄" is two UTF-16 units and one code point: caret 3 is code point 2.
    await act(async () => {
      await view.result.current.splitLine("a", {
        kind: "text_offset",
        offset: 3,
        text: "𝔄b cd",
      });
    });
    expect(splitPartLine).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "a",
      { kind: "text_offset", offset: 2, text: "𝔄b cd" },
    );
  });

  it("sends a drawn line cut in page coordinates", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.splitLine("a", {
        kind: "line",
        points: [
          [10, 0],
          [10, 50],
        ],
      });
    });

    expect(splitPartLine).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      "a",
      {
        kind: "line",
        points: [
          [10, 0],
          [10, 50],
        ],
      },
    );
  });

  it("does not ask the server when the caret is at either end", async () => {
    const view = setup();

    await act(async () => {
      await view.result.current.splitLine("a", {
        kind: "text_offset",
        offset: 0,
        text: "abc",
      });
      await view.result.current.splitLine("a", {
        kind: "text_offset",
        offset: 3,
        text: "abc",
      });
    });

    expect(splitPartLine).not.toHaveBeenCalled();
  });

  it("reports a refusal and keeps the lines", async () => {
    splitPartLine.mockRejectedValueOnce(new ApiError("Cut misses", 422));
    const view = setup();

    let ok = true;
    await act(async () => {
      ok = await view.result.current.splitLine("a", {
        kind: "line",
        points: [
          [0, 0],
          [1, 1],
        ],
      });
    });

    expect(ok).toBe(false);
    expect(view.onError).toHaveBeenCalledWith("Cut misses");
    expect(view.setLines).not.toHaveBeenCalled();
  });

  it("does not paint an old page's lines over the new page", async () => {
    let answer: (lines: unknown) => void = () => undefined;
    splitPartLine.mockReturnValueOnce(
      new Promise((resolve) => {
        answer = resolve;
      }),
    );
    const view = setup();

    let pending: Promise<boolean> = Promise.resolve(false);
    act(() => {
      pending = view.result.current.splitLine("a", {
        kind: "text_offset",
        offset: 1,
        text: "ab",
      });
    });
    view.rerender({ partId: "part-2" });
    await act(async () => {
      answer([line("a", 0)]);
      await pending;
    });

    expect(view.setLines).not.toHaveBeenCalled();
    expect(view.onSplit).not.toHaveBeenCalled();
  });

  it("takes the undo point first and passes its id on", async () => {
    const takeUndoPoint = vi.fn().mockResolvedValue("snap-1");
    const view = setup(takeUndoPoint);

    await act(async () => {
      await view.result.current.splitLine("a", {
        kind: "line",
        points: [
          [0, 0],
          [0, 9],
        ],
      });
    });

    expect(takeUndoPoint.mock.invocationCallOrder[0]).toBeLessThan(
      splitPartLine.mock.invocationCallOrder[0],
    );
    expect(view.onSplit).toHaveBeenCalledWith(line("a", 0), "a", "snap-1");
  });

  it("writes nothing when the undo point cannot be saved", async () => {
    const view = setup(vi.fn().mockResolvedValue(null));

    let done: boolean | undefined;
    await act(async () => {
      done = await view.result.current.splitLine("a", {
        kind: "line",
        points: [
          [0, 0],
          [0, 9],
        ],
      });
    });

    expect(done).toBe(false);
    expect(splitPartLine).not.toHaveBeenCalled();
    expect(view.onSplit).not.toHaveBeenCalled();
  });
});
