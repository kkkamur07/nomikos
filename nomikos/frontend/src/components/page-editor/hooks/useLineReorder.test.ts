import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api, type LineResponse } from "../../../api/client";
import { useCanvasUndo } from "./useCanvasUndo";
import { moveLineId, reorderLineIds, useLineReorder } from "./useLineReorder";

function makeLine(id: string, order: number): LineResponse {
  return {
    id,
    part_id: "part-1",
    block_id: null,
    order,
    kind: "polygon",
    points: [
      [0, order * 20],
      [100, order * 20],
      [100, order * 20 + 15],
      [0, order * 20 + 15],
    ],
    source: "manual",
    source_metadata: null,
    kraken_ceiling: null,
    manual_geometry: true,
    line_transcriptions: [],
    created_at: "2026-06-16T10:00:00Z",
  } as unknown as LineResponse;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("reorderLineIds / moveLineId", () => {
  it("moves an item to a new index and returns the same array on no-ops", () => {
    const ids = ["a", "b", "c"];
    expect(reorderLineIds(ids, 2, 0)).toEqual(["c", "a", "b"]);
    expect(reorderLineIds(ids, 0, 2)).toEqual(["b", "c", "a"]);
    expect(reorderLineIds(ids, 1, 1)).toBe(ids);
    expect(reorderLineIds(ids, -1, 1)).toBe(ids);
    expect(reorderLineIds(ids, 0, 5)).toBe(ids);

    expect(moveLineId(ids, "b", "up")).toEqual(["b", "a", "c"]);
    expect(moveLineId(ids, "b", "down")).toEqual(["a", "c", "b"]);
    expect(moveLineId(ids, "a", "up")).toBe(ids);
    expect(moveLineId(ids, "c", "down")).toBe(ids);
  });
});

describe("useLineReorder", () => {
  it("optimistically reorders, persists via API, and records an undo entry", async () => {
    const initial = [makeLine("a", 0), makeLine("b", 1), makeLine("c", 2)];
    const serverResponse = [
      makeLine("b", 0),
      makeLine("a", 1),
      makeLine("c", 2),
    ];
    const reorderSpy = vi
      .spyOn(api, "reorderPartLines")
      .mockResolvedValueOnce(serverResponse);
    const setLines = vi.fn();
    const onRecordEdit = vi.fn();
    const onReordered = vi.fn();
    const onError = vi.fn();

    const { result } = renderHook(() =>
      useLineReorder({
        projectId: "proj-1",
        documentId: "doc-1",
        partId: "part-1",
        lines: initial,
        setLines,
        onError,
        onRecordEdit,
        onReordered,
      }),
    );

    let ok = false;
    await act(async () => {
      ok = await result.current.moveLine("b", "up");
    });

    expect(ok).toBe(true);
    expect(reorderSpy).toHaveBeenCalledWith("proj-1", "doc-1", "part-1", [
      "b",
      "a",
      "c",
    ]);
    // First call is optimistic, second is server confirmation.
    expect(setLines).toHaveBeenCalledTimes(2);
    expect(setLines.mock.calls[0][0].map((l: LineResponse) => l.id)).toEqual([
      "b",
      "a",
      "c",
    ]);
    expect(onRecordEdit).toHaveBeenCalledWith({
      kind: "reorder",
      before: ["a", "b", "c"],
      after: ["b", "a", "c"],
    });
    expect(onReordered).toHaveBeenCalledWith(serverResponse);
    expect(onError).toHaveBeenCalledWith(null);
  });

  it("rolls back optimistic order and reports an error when the API fails", async () => {
    const initial = [makeLine("a", 0), makeLine("b", 1)];
    vi.spyOn(api, "reorderPartLines").mockRejectedValueOnce(
      new Error("network down"),
    );
    const setLines = vi.fn();
    const onRecordEdit = vi.fn();
    const onError = vi.fn();

    const { result } = renderHook(() =>
      useLineReorder({
        projectId: "proj-1",
        documentId: "doc-1",
        partId: "part-1",
        lines: initial,
        setLines,
        onError,
        onRecordEdit,
      }),
    );

    let ok = true;
    await act(async () => {
      ok = await result.current.moveLineToIndex("b", 0);
    });

    expect(ok).toBe(false);
    expect(onRecordEdit).not.toHaveBeenCalled();
    expect(setLines).toHaveBeenCalledTimes(2);
    expect(setLines.mock.calls[1][0].map((l: LineResponse) => l.id)).toEqual([
      "a",
      "b",
    ]);
    expect(onError).toHaveBeenCalledWith(
      expect.stringContaining("network down"),
    );
  });

  it("integrates with useCanvasUndo to undo and redo reorders via API", async () => {
    let lines = [makeLine("b", 0), makeLine("a", 1)];
    const linesRef = { current: lines };
    const applyLocalLines = (next: LineResponse[]) => {
      lines = next;
      linesRef.current = next;
    };
    const reorderSpy = vi
      .spyOn(api, "reorderPartLines")
      .mockResolvedValueOnce([makeLine("a", 0), makeLine("b", 1)])
      .mockResolvedValueOnce([makeLine("b", 0), makeLine("a", 1)]);

    const { result } = renderHook(() =>
      useCanvasUndo({
        projectId: "proj-1",
        documentId: "doc-1",
        partId: "part-1",
        linesRef,
        applyLocalLines,
        blocks: [],
        selectedSegmentId: null,
        setSelectedSegmentId: vi.fn(),
      }),
    );

    act(() => {
      result.current.recordEdit({
        kind: "reorder",
        before: ["a", "b"],
        after: ["b", "a"],
      });
    });

    await act(async () => {
      await result.current.replay("undo");
    });
    expect(reorderSpy).toHaveBeenNthCalledWith(1, "proj-1", "doc-1", "part-1", [
      "a",
      "b",
    ]);
    expect(lines.map((l) => l.id)).toEqual(["a", "b"]);

    await act(async () => {
      await result.current.replay("redo");
    });
    expect(reorderSpy).toHaveBeenNthCalledWith(2, "proj-1", "doc-1", "part-1", [
      "b",
      "a",
    ]);
    expect(lines.map((l) => l.id)).toEqual(["b", "a"]);
  });
});
