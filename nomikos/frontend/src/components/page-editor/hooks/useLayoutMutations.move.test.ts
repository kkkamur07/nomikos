import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { LinePoint, LineResponse } from "../../../api/client";
import type { api } from "../../../api/client";
import { useLayoutMutations } from "./useLayoutMutations";

const patchPartLine = vi.fn();
const getPagePairing = vi.fn();
const listPartLines = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    patchPartLine: (...args: Parameters<typeof api.patchPartLine>) =>
      patchPartLine(...args),
    getPagePairing: (...args: Parameters<typeof api.getPagePairing>) =>
      getPagePairing(...args),
    listPartLines: (...args: Parameters<typeof api.listPartLines>) =>
      listPartLines(...args),
  },
}));

function line(id: string, top: number): LineResponse {
  return {
    id,
    order: top,
    points: [
      [0, top],
      [10, top],
      [10, top + 5],
    ],
    baseline: { type: "LineString", coordinates: [[0, top + 4]] },
    source: "machine",
  } as unknown as LineResponse;
}

/** What the server holds: a saved write lands here, the re-read reads it. */
let server = new Map<string, LineResponse>();

function serve(id: string, body: Partial<LineResponse>) {
  const saved = { ...server.get(id), ...body, source: "manual" };
  server.set(id, saved as LineResponse);
  return Promise.resolve(saved);
}

function setup() {
  let lines = [line("a", 0), line("b", 10), line("c", 20)];
  const setLineError = vi.fn();
  const view = renderHook(() =>
    useLayoutMutations({
      projectId: "p",
      documentId: "d",
      partId: "part",
      layout: { blocks: [], lines: [] },
      setLayout: vi.fn(),
      lines,
      setLines: (next) => {
        lines = typeof next === "function" ? next(lines) : next;
      },
      setLineError,
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      setPairingError: vi.fn(),
      selectedSegmentId: null,
      setSelectedSegmentId: vi.fn(),
      setApprovedTextDraft: vi.fn(),
      onDrawComplete: vi.fn(),
      setSubmissionRefusal: vi.fn(),
      trackJobAndWait: vi.fn(),
    }),
  );
  return { view, setLineError, current: () => lines };
}

describe("useLayoutMutations moveSegments", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    server = new Map(
      [line("a", 0), line("b", 10), line("c", 20)].map((l) => [l.id, l]),
    );
    listPartLines.mockImplementation(() =>
      Promise.resolve([...server.values()]),
    );
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      serve(id, body),
    );
    getPagePairing.mockResolvedValue({ text_lines: [], progress: null });
  });

  it("moves outline and baseline of every segment, one undo step back", async () => {
    const { view, current } = setup();

    await act(() => view.result.current.moveSegments(["a", "b"], [3, -2]));

    expect(patchPartLine).toHaveBeenCalledTimes(2);
    expect(patchPartLine).toHaveBeenCalledWith("p", "d", "part", "a", {
      points: [
        [3, -2],
        [13, -2],
        [13, 3],
      ],
      baseline: { type: "LineString", coordinates: [[3, 2]] },
    });
    expect(current().find((l) => l.id === "c")?.points[0]).toEqual([0, 20]);
    expect(current().find((l) => l.id === "b")?.source).toBe("manual");

    patchPartLine.mockClear();
    await act(() => view.result.current.undoEdit());

    expect(patchPartLine).toHaveBeenCalledTimes(2);
    expect(patchPartLine).toHaveBeenCalledWith("p", "d", "part", "b", {
      points: [
        [0, 10],
        [10, 10],
        [10, 15],
      ],
      baseline: { type: "LineString", coordinates: [[0, 14]] },
    });
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([0, 0]);
  });

  it("puts back a segment whose write fails and records only the rest", async () => {
    const { view, current, setLineError } = setup();
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      id === "b"
        ? Promise.reject(new Error("nope"))
        : Promise.resolve({ id, ...body }),
    );

    await act(() => view.result.current.moveSegments(["a", "b"], [5, 0]));

    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([5, 0]);
    expect(current().find((l) => l.id === "b")?.points[0]).toEqual([0, 10]);
    expect(current().find((l) => l.id === "b")?.source).toBe("machine");
    expect(setLineError).toHaveBeenLastCalledWith(expect.any(String));

    patchPartLine.mockClear();
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      Promise.resolve({ id, ...body }),
    );
    await act(() => view.result.current.undoEdit());
    expect(patchPartLine).toHaveBeenCalledTimes(1);
    expect(patchPartLine.mock.calls[0][3]).toBe("a");
  });

  it("saves quick moves in press order, whatever order the server answers", async () => {
    const { view, current } = setup();
    const pending: { id: string; body: unknown; resolve: () => void }[] = [];
    patchPartLine.mockImplementation(
      (_p, _d, _part, id, body) =>
        new Promise((resolve) =>
          pending.push({ id, body, resolve: () => resolve({ id, ...body }) }),
        ),
    );

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = view.result.current.moveSegments(["a"], [5, 0]);
      second = view.result.current.moveSegments(["a"], [5, 0]);
    });
    // Both show at once; only the first press is on the wire.
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([10, 0]);
    await act(async () => {
      await Promise.resolve();
    });
    expect(pending).toHaveLength(1);

    await act(async () => {
      pending[0].resolve();
      await first;
    });
    expect(pending).toHaveLength(2);
    await act(async () => {
      pending[1].resolve();
      await second;
    });

    const saved = pending.map(
      (call) => (call.body as { points: number[][] }).points[0],
    );
    expect(saved).toEqual([
      [5, 0],
      [10, 0],
    ]);

    // History in press order: one undo takes back the second press only.
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      Promise.resolve({ id, ...body }),
    );
    patchPartLine.mockClear();
    await act(() => view.result.current.undoEdit());
    expect(patchPartLine.mock.calls[0][4].points[0]).toEqual([5, 0]);
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([5, 0]);
  });

  it("two quick moves that both fail leave the box where the server holds it", async () => {
    const { view, current, setLineError } = setup();
    patchPartLine.mockRejectedValue(new Error("nope"));

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = view.result.current.moveSegments(["a"], [5, 0]);
      second = view.result.current.moveSegments(["a"], [5, 0]);
    });
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([10, 0]);
    await act(async () => {
      await first;
      await second;
    });

    // The second move was built on the failed first, so it is never sent.
    expect(patchPartLine).toHaveBeenCalledTimes(1);
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([0, 0]);
    expect(current().find((l) => l.id === "a")?.source).toBe("machine");
    expect(setLineError).toHaveBeenLastCalledWith(expect.any(String));
    expect(view.result.current.canUndo).toBe(false);

    patchPartLine.mockClear();
    await act(() => view.result.current.undoEdit());
    expect(patchPartLine).not.toHaveBeenCalled();
  });

  it("falls back to the last saved position when the re-read fails too", async () => {
    const { view, current } = setup();
    patchPartLine.mockRejectedValue(new Error("nope"));
    listPartLines.mockRejectedValue(new Error("offline"));

    await act(() => view.result.current.moveSegments(["a"], [5, 0]));

    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([0, 0]);
    expect(current().find((l) => l.id === "a")?.source).toBe("machine");
  });

  it("a failed move keeps a vertex edit the server took while it was pending", async () => {
    const { view, current, setLineError } = setup();
    let failMove!: () => void;
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      body.baseline
        ? new Promise((_resolve, reject) => {
            failMove = () => reject(new Error("nope"));
          })
        : serve(id, body),
    );

    let move!: Promise<void>;
    act(() => {
      move = view.result.current.moveSegments(["a"], [5, 0]);
    });
    await act(async () => {
      await Promise.resolve();
    });
    const edited: LinePoint[] = [
      [5, 0],
      [20, 0],
      [15, 5],
    ];
    await act(() => view.result.current.updateSegmentPoints("a", edited));
    expect(current().find((l) => l.id === "a")?.points).toEqual(edited);

    await act(async () => {
      failMove();
      await move;
    });

    expect(listPartLines).toHaveBeenCalledTimes(1);
    expect(current().find((l) => l.id === "a")?.points).toEqual(edited);
    expect(setLineError).toHaveBeenLastCalledWith(expect.any(String));
  });

  it("ignores a nudge on a box whose failed move is still being re-read", async () => {
    const { view, current } = setup();
    patchPartLine.mockRejectedValueOnce(new Error("nope"));
    let finishReread!: () => void;
    listPartLines.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishReread = () => resolve([...server.values()]);
        }),
    );

    let move!: Promise<void>;
    act(() => {
      move = view.result.current.moveSegments(["a"], [5, 0]);
    });
    await vi.waitFor(() => expect(listPartLines).toHaveBeenCalledTimes(1));

    // Pressed while the re-read is out: not shown, not queued, not sent.
    let nudge!: Promise<void>;
    act(() => {
      nudge = view.result.current.moveSegments(["a"], [5, 0]);
    });
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([5, 0]);

    await act(async () => {
      finishReread();
      await move;
      await nudge;
    });

    expect(current().find((l) => l.id === "a")?.points).toEqual(
      server.get("a")?.points,
    );
    expect(patchPartLine).toHaveBeenCalledTimes(1);
    expect(view.result.current.canUndo).toBe(false);

    // Once the box is restored, the next nudge saves as usual.
    await act(() => view.result.current.moveSegments(["a"], [5, 0]));
    expect(patchPartLine).toHaveBeenCalledTimes(2);
    expect(patchPartLine.mock.calls[1][4].points[0]).toEqual([5, 0]);
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([5, 0]);
    expect(view.result.current.canUndo).toBe(true);
  });

  it("a failed move after a saved one goes back to the saved position", async () => {
    const { view, current, setLineError } = setup();
    patchPartLine
      .mockImplementationOnce((_p, _d, _part, id, body) => serve(id, body))
      .mockImplementationOnce(() => Promise.reject(new Error("nope")));

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = view.result.current.moveSegments(["a"], [5, 0]);
      second = view.result.current.moveSegments(["a"], [5, 0]);
    });
    await act(async () => {
      await first;
      await second;
    });

    expect(patchPartLine).toHaveBeenCalledTimes(2);
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([5, 0]);
    expect(setLineError).toHaveBeenLastCalledWith(expect.any(String));

    // One history entry: the saved first move.
    patchPartLine.mockClear();
    await act(() => view.result.current.undoEdit());
    expect(patchPartLine).toHaveBeenCalledTimes(1);
    expect(patchPartLine.mock.calls[0][4].points[0]).toEqual([0, 0]);
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([0, 0]);
    expect(view.result.current.canUndo).toBe(false);
  });

  it("an undo that half fails keeps the saved boxes and retries only the rest", async () => {
    const { view, current, setLineError } = setup();
    await act(() => view.result.current.moveSegments(["a", "b"], [5, 0]));
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      id === "b"
        ? Promise.reject(new Error("nope"))
        : Promise.resolve({ id, ...body }),
    );

    await act(() => view.result.current.undoEdit());

    // a is back where it started (the server took it); b still shows moved,
    // which is what the server still holds for it.
    expect(current().find((l) => l.id === "a")?.points[0]).toEqual([0, 0]);
    expect(current().find((l) => l.id === "b")?.points[0]).toEqual([5, 10]);
    expect(setLineError).toHaveBeenLastCalledWith(expect.any(String));

    patchPartLine.mockClear();
    patchPartLine.mockImplementation((_p, _d, _part, id, body) =>
      Promise.resolve({ id, ...body }),
    );
    await act(() => view.result.current.undoEdit());
    expect(patchPartLine).toHaveBeenCalledTimes(1);
    expect(patchPartLine.mock.calls[0][3]).toBe("b");
    expect(current().find((l) => l.id === "b")?.points[0]).toEqual([0, 10]);

    // Redo walks back the same way: b's retried half first, then a's.
    patchPartLine.mockClear();
    await act(() => view.result.current.redoEdit());
    expect(patchPartLine.mock.calls.map((call) => call[3])).toEqual(["b"]);
    patchPartLine.mockClear();
    await act(() => view.result.current.redoEdit());
    expect(patchPartLine.mock.calls.map((call) => call[3])).toEqual(["a"]);
  });
});
