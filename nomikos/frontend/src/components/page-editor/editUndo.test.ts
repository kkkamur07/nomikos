import { describe, expect, it } from "vitest";

import type { LineResponse } from "../../api/client";
import {
  applyCanvasEdit,
  applyCanvasEditInverse,
  pushEditOntoStack,
  remapSegmentIdInCanvasEdit,
  type CanvasEdit,
} from "./editUndo";

const baseLine = (overrides: Partial<LineResponse> = {}): LineResponse => ({
  id: "line-1",
  part_id: "part-1",
  block_id: null,
  order: 0,
  kind: "polygon",
  points: [
    [0, 0],
    [10, 0],
    [10, 10],
    [0, 10],
  ],
  source: "manual",
  source_metadata: null,
  kraken_ceiling: null,
  manual_geometry: true,
  line_transcriptions: [],
  created_at: "2026-06-16T10:00:00Z",
  ...overrides,
});

describe("editUndo", () => {
  it("applies and inverts point edits", () => {
    const before = baseLine().points;
    const after: [number, number][] = [
      [0, 0],
      [20, 0],
      [10, 10],
      [0, 10],
    ];
    const edit: CanvasEdit = {
      kind: "points",
      segmentId: "line-1",
      before,
      after,
    };
    const lines = [baseLine()];
    const forward = applyCanvasEdit(lines, edit);
    expect(forward[0].points).toEqual(after);
    expect(applyCanvasEditInverse(forward, edit)[0].points).toEqual(before);
  });

  it("applies and inverts create / delete edits", () => {
    const created = baseLine({ id: "line-2", order: 1 });
    const createEdit: CanvasEdit = { kind: "create", line: created };
    const withCreated = applyCanvasEdit([baseLine()], createEdit);
    expect(withCreated.map((line) => line.id)).toEqual(["line-1", "line-2"]);
    expect(applyCanvasEditInverse(withCreated, createEdit)).toEqual([
      baseLine(),
    ]);

    const deleteEdit: CanvasEdit = { kind: "delete", line: created };
    const without = applyCanvasEdit(withCreated, deleteEdit);
    expect(without.map((line) => line.id)).toEqual(["line-1"]);
    expect(
      applyCanvasEditInverse(without, deleteEdit).map((line) => line.id),
    ).toEqual(["line-1", "line-2"]);
  });

  it("caps the undo stack size", () => {
    const edits = Array.from({ length: 3 }, (_, index) => ({
      kind: "points" as const,
      segmentId: "line-1",
      before: baseLine().points,
      after: baseLine().points.map(
        ([x, y]) => [x + index, y] as [number, number],
      ),
    }));
    let stack: CanvasEdit[] = [];
    for (const edit of edits) {
      stack = pushEditOntoStack(stack, edit, 2);
    }
    expect(stack).toHaveLength(2);
    expect(stack[0]).toEqual(edits[1]);
    expect(stack[1]).toEqual(edits[2]);
  });
});

describe("editUndo move", () => {
  it("applies and inverts a group move, outline and baseline, as one step", () => {
    const a = baseLine({ id: "a", source: "machine" });
    const b = baseLine({ id: "b", order: 1 });
    const other = baseLine({ id: "c", order: 2 });
    const shifted: [number, number][] = [
      [5, 0],
      [15, 0],
      [15, 10],
      [5, 10],
    ];
    const edit: CanvasEdit = {
      kind: "move",
      moves: ["a", "b"].map((segmentId) => ({
        segmentId,
        before: { points: a.points, baseline: { points: [[0, 8]] } },
        after: { points: shifted, baseline: { points: [[5, 8]] } },
      })),
    };

    const moved = applyCanvasEdit([a, b, other], edit);
    expect(moved.map((line) => line.points)).toEqual([
      shifted,
      shifted,
      other.points,
    ]);
    expect(moved[0].baseline).toEqual({ points: [[5, 8]] });
    expect(moved[0].source).toBe("manual");

    const back = applyCanvasEditInverse(moved, edit);
    expect(back.map((line) => line.points)).toEqual([
      a.points,
      b.points,
      other.points,
    ]);
    expect(back[1].baseline).toEqual({ points: [[0, 8]] });
  });
});

describe("editUndo reorder", () => {
  it("applies and inverts a line reorder and updates dense orders", () => {
    const a = baseLine({ id: "a", order: 0 });
    const b = baseLine({ id: "b", order: 1 });
    const c = baseLine({ id: "c", order: 2 });
    const edit: CanvasEdit = {
      kind: "reorder",
      before: ["a", "b", "c"],
      after: ["c", "a", "b"],
    };

    const reordered = applyCanvasEdit([a, b, c], edit);
    expect(reordered.map((line) => [line.id, line.order])).toEqual([
      ["c", 0],
      ["a", 1],
      ["b", 2],
    ]);

    const restored = applyCanvasEditInverse(reordered, edit);
    expect(restored.map((line) => [line.id, line.order])).toEqual([
      ["a", 0],
      ["b", 1],
      ["c", 2],
    ]);
  });
});

describe("editUndo text and baseline", () => {
  it("applies and inverts single and batch text edits including tags", () => {
    const a = baseLine({ id: "a", order: 0 });
    const b = baseLine({ id: "b", order: 1 });
    const edit: CanvasEdit = {
      kind: "text",
      transcriptionId: "gt-1",
      changes: [
        {
          lineId: "a",
          beforeText: "old a",
          afterText: "new a",
          beforeTags: [],
          afterTags: [{ tag_id: "tag-1", offset: 0, length: 3 }],
        },
        {
          lineId: "b",
          beforeText: "",
          afterText: "approved b",
        },
      ],
    };

    const forward = applyCanvasEdit([a, b], edit);
    expect(forward[0].line_transcriptions[0].text).toBe("new a");
    expect(forward[0].line_transcriptions[0].text_tags).toEqual([
      { tag_id: "tag-1", offset: 0, length: 3 },
    ]);
    expect(forward[1].line_transcriptions[0].text).toBe("approved b");

    const back = applyCanvasEditInverse(forward, edit);
    expect(back[0].line_transcriptions[0].text).toBe("old a");
    expect(back[0].line_transcriptions[0].text_tags).toEqual([]);
    expect(back[1].line_transcriptions[0].text).toBe("");
  });

  it("applies and inverts baseline geometry edits", () => {
    const a = baseLine({
      id: "a",
      baseline: {
        points: [
          [0, 5],
          [10, 5],
        ],
      },
      manual_geometry: false,
    });
    const edit: CanvasEdit = {
      kind: "baseline",
      lineId: "a",
      before: {
        baseline: {
          points: [
            [0, 5],
            [10, 5],
          ],
        },
        manual_geometry: false,
      },
      after: {
        baseline: {
          points: [
            [0, 10],
            [10, 10],
          ],
        },
        manual_geometry: true,
      },
    };

    const forward = applyCanvasEdit([a], edit);
    expect(forward[0].baseline).toEqual({
      points: [
        [0, 10],
        [10, 10],
      ],
    });
    expect(forward[0].manual_geometry).toBe(true);

    const back = applyCanvasEditInverse(forward, edit);
    expect(back[0].baseline).toEqual({
      points: [
        [0, 5],
        [10, 5],
      ],
    });
    expect(back[0].manual_geometry).toBe(false);
  });

  it("remaps segment ids across all CanvasEdit kinds after delete-undo", () => {
    const pts: [number, number][] = [
      [0, 0],
      [1, 0],
      [1, 1],
    ];
    expect(
      remapSegmentIdInCanvasEdit(
        { kind: "points", segmentId: "old", before: pts, after: pts },
        "old",
        "new",
      ),
    ).toMatchObject({ segmentId: "new" });
    expect(
      remapSegmentIdInCanvasEdit(
        {
          kind: "move",
          moves: [
            {
              segmentId: "old",
              before: { points: pts, baseline: null },
              after: { points: pts, baseline: null },
            },
          ],
        },
        "old",
        "new",
      ),
    ).toMatchObject({ moves: [{ segmentId: "new" }] });
    expect(
      remapSegmentIdInCanvasEdit(
        { kind: "reorder", before: ["old", "b"], after: ["b", "old"] },
        "old",
        "new",
      ),
    ).toMatchObject({ before: ["new", "b"], after: ["b", "new"] });
    expect(
      remapSegmentIdInCanvasEdit(
        {
          kind: "text",
          transcriptionId: "gt",
          changes: [{ lineId: "old", beforeText: "a", afterText: "b" }],
        },
        "old",
        "new",
      ),
    ).toMatchObject({ changes: [{ lineId: "new" }] });
    expect(
      remapSegmentIdInCanvasEdit(
        { kind: "baseline", lineId: "old", before: {}, after: {} },
        "old",
        "new",
      ),
    ).toMatchObject({ lineId: "new" });
  });
});
