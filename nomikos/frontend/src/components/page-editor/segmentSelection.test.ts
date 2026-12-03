/**
 * Picking several segments without losing the one already picked.
 *
 * The rules that matter are the ones a click can get wrong: the first
 * additive click has to keep what was selected, an additive click on a member
 * has to remove it, and a group that falls back to one member has to stop
 * being a group. Each of those failing looks like the canvas "forgetting" a
 * segment, which is the report every one of them would produce.
 */
import { describe, expect, it } from "vitest";

import {
  boxFromCorners,
  EMPTY_SELECTION,
  inPageOrder,
  isAdditiveClick,
  MAX_GROUP_SEGMENTS,
  MAX_MERGE_SEGMENTS,
  polygonIntersectsBox,
  prunedGroup,
  segmentIdsInBox,
  selectionAfterBox,
  selectedSegmentIdsOf,
  vertexSelectionAfterClick,
  vertexSelectionAfterBox,
  escapeStep,
  nudgeDelta,
  translatePoints,
  translateVertices,
  selectionAfterClick,
  vertexIndicesInBox,
  withoutVertices,
  type SegmentSelection,
} from "./segmentSelection";

const plain = { shiftKey: false, metaKey: false, ctrlKey: false };

describe("isAdditiveClick", () => {
  it("treats shift, cmd and ctrl alike", () => {
    expect(isAdditiveClick({ ...plain, shiftKey: true })).toBe(true);
    expect(isAdditiveClick({ ...plain, metaKey: true })).toBe(true);
    expect(isAdditiveClick({ ...plain, ctrlKey: true })).toBe(true);
  });

  it("leaves an unmodified click alone", () => {
    expect(isAdditiveClick(plain)).toBe(false);
  });
});

describe("selectionAfterClick", () => {
  it("selects one segment and drops any group on a plain click", () => {
    const grouped: SegmentSelection = { anchorId: "b", groupIds: ["a", "b"] };
    expect(selectionAfterClick(grouped, "c", false)).toEqual({
      anchorId: "c",
      groupIds: [],
    });
  });

  it("pulls the already-selected segment into the first additive click", () => {
    const one: SegmentSelection = { anchorId: "a", groupIds: [] };
    expect(selectionAfterClick(one, "b", true)).toEqual({
      anchorId: "b",
      groupIds: ["a", "b"],
    });
  });

  it("adds to a group that already exists", () => {
    const two: SegmentSelection = { anchorId: "b", groupIds: ["a", "b"] };
    expect(selectionAfterClick(two, "c", true)).toEqual({
      anchorId: "c",
      groupIds: ["a", "b", "c"],
    });
  });

  it("removes a member that is clicked again", () => {
    const three: SegmentSelection = {
      anchorId: "c",
      groupIds: ["a", "b", "c"],
    };
    expect(selectionAfterClick(three, "b", true)).toEqual({
      anchorId: "c",
      groupIds: ["a", "c"],
    });
  });

  it("stops being a group once only one member is left", () => {
    const two: SegmentSelection = { anchorId: "b", groupIds: ["a", "b"] };
    expect(selectionAfterClick(two, "b", true)).toEqual({
      anchorId: "a",
      groupIds: [],
    });
  });

  it("an additive click with nothing selected is an ordinary selection", () => {
    expect(selectionAfterClick(EMPTY_SELECTION, "a", true)).toEqual({
      anchorId: "a",
      groupIds: [],
    });
  });
});

describe("prunedGroup", () => {
  it("drops ids the page no longer has", () => {
    expect(prunedGroup(["a", "b", "c"], ["a", "c"])).toEqual(["a", "c"]);
  });

  it("collapses a group left with one survivor", () => {
    expect(prunedGroup(["a", "b"], ["a"])).toEqual([]);
  });

  it("returns the same array when nothing went away", () => {
    const group = ["a", "b"];
    expect(prunedGroup(group, ["a", "b", "c"])).toBe(group);
  });
});

describe("inPageOrder", () => {
  it("reads the group back in the order the page has it", () => {
    expect(inPageOrder(["c", "a"], ["a", "b", "c", "d"])).toEqual(["a", "c"]);
  });
});

describe("polygonIntersectsBox", () => {
  const square: [number, number][] = [
    [10, 10],
    [20, 10],
    [20, 20],
    [10, 20],
  ];

  it("hits when a vertex is inside the box", () => {
    expect(
      polygonIntersectsBox(square, boxFromCorners([15, 15], [30, 30])),
    ).toBe(true);
  });

  it("hits when the box sits wholly inside the polygon", () => {
    expect(
      polygonIntersectsBox(square, boxFromCorners([12, 12], [14, 14])),
    ).toBe(true);
  });

  it("hits when only edges cross (a thin box through the middle)", () => {
    expect(
      polygonIntersectsBox(square, boxFromCorners([0, 14], [30, 16])),
    ).toBe(true);
  });

  it("misses a box beside the polygon", () => {
    expect(
      polygonIntersectsBox(square, boxFromCorners([21, 0], [40, 40])),
    ).toBe(false);
  });

  it("misses with no points", () => {
    expect(polygonIntersectsBox([], boxFromCorners([0, 0], [1, 1]))).toBe(
      false,
    );
  });

  it("accepts a box dragged from any corner", () => {
    expect(boxFromCorners([30, 5], [15, 25])).toEqual({
      minX: 15,
      minY: 5,
      maxX: 30,
      maxY: 25,
    });
  });
});

describe("segmentIdsInBox and selectionAfterBox", () => {
  const segments = [
    {
      id: "a",
      points: [
        [0, 0],
        [10, 0],
        [10, 5],
        [0, 5],
      ] as [number, number][],
    },
    {
      id: "b",
      points: [
        [0, 10],
        [10, 10],
        [10, 15],
        [0, 15],
      ] as [number, number][],
    },
    {
      id: "c",
      points: [
        [0, 40],
        [10, 40],
        [10, 45],
        [0, 45],
      ] as [number, number][],
    },
  ];

  it("collects every segment the box touches, in page order", () => {
    expect(segmentIdsInBox(segments, boxFromCorners([5, 3], [6, 12]))).toEqual([
      "a",
      "b",
    ]);
  });

  it("adds to the existing group and keeps the anchor", () => {
    expect(
      selectionAfterBox({ anchorId: "c", groupIds: [] }, ["a", "b"]),
    ).toEqual({ anchorId: "c", groupIds: ["c", "a", "b"] });
  });

  it("does not duplicate members already in the group", () => {
    expect(
      selectionAfterBox({ anchorId: "a", groupIds: ["a", "b"] }, ["b", "c"]),
    ).toEqual({ anchorId: "a", groupIds: ["a", "b", "c"] });
  });

  it("a box around one segment with nothing selected selects just it", () => {
    expect(selectionAfterBox(EMPTY_SELECTION, ["b"])).toEqual({
      anchorId: "b",
      groupIds: [],
    });
  });

  it("anchors on the first boxed segment when nothing was selected", () => {
    expect(selectionAfterBox(EMPTY_SELECTION, ["b", "c"])).toEqual({
      anchorId: "b",
      groupIds: ["b", "c"],
    });
  });

  it("goes past the merge cap but stops at the group cap", () => {
    const ids = Array.from({ length: 600 }, (_, index) => `s${index}`);
    const next = selectionAfterBox(EMPTY_SELECTION, ids);
    expect(next.groupIds).toHaveLength(MAX_GROUP_SEGMENTS);
    expect(MAX_GROUP_SEGMENTS).toBeGreaterThan(MAX_MERGE_SEGMENTS);
  });
});

describe("vertexIndicesInBox and withoutVertices", () => {
  const polygon: [number, number][] = [
    [0, 0],
    [10, 0],
    [20, 0],
    [20, 10],
    [0, 10],
  ];

  it("selects the vertices inside the box", () => {
    expect(
      vertexIndicesInBox(polygon, boxFromCorners([5, -1], [25, 1])),
    ).toEqual([1, 2]);
  });

  it("removes the chosen vertices in one go", () => {
    expect(withoutVertices(polygon, [1, 2])).toEqual([
      [0, 0],
      [20, 10],
      [0, 10],
    ]);
  });

  it("refuses when fewer than three vertices would remain", () => {
    expect(withoutVertices(polygon, [0, 1, 2])).toBeNull();
  });
});

describe("selection model helpers", () => {
  it("a plain box replaces the selection; Shift adds", () => {
    expect(
      selectionAfterBox({ anchorId: "a", groupIds: [] }, ["b", "c"], false),
    ).toEqual({ anchorId: "b", groupIds: ["b", "c"] });
    expect(
      selectionAfterBox({ anchorId: "a", groupIds: [] }, ["b"], true),
    ).toEqual({ anchorId: "a", groupIds: ["a", "b"] });
    expect(
      selectionAfterBox({ anchorId: "a", groupIds: [] }, [], false),
    ).toEqual(EMPTY_SELECTION);
  });

  it("lists the selected ids, group first", () => {
    expect(selectedSegmentIdsOf({ anchorId: "a", groupIds: [] })).toEqual([
      "a",
    ]);
    expect(
      selectedSegmentIdsOf({ anchorId: "b", groupIds: ["a", "b"] }),
    ).toEqual(["a", "b"]);
    expect(selectedSegmentIdsOf(EMPTY_SELECTION)).toEqual([]);
  });

  it("vertex clicks replace or toggle", () => {
    expect(vertexSelectionAfterClick([1, 2], 3, false)).toEqual([3]);
    expect(vertexSelectionAfterClick([1, 2], 3, true)).toEqual([1, 2, 3]);
    expect(vertexSelectionAfterClick([1, 2], 2, true)).toEqual([1]);
  });

  it("vertex boxes replace or add without repeats", () => {
    expect(vertexSelectionAfterBox([1], [2, 3], false)).toEqual([2, 3]);
    expect(vertexSelectionAfterBox([1, 2], [2, 3], true)).toEqual([1, 2, 3]);
  });

  it("Esc steps out one layer at a time", () => {
    expect(escapeStep({ pointLevel: true, selectedVertexCount: 2 })).toBe(
      "clearVertices",
    );
    expect(escapeStep({ pointLevel: true, selectedVertexCount: 0 })).toBe(
      "leavePoints",
    );
    expect(escapeStep({ pointLevel: false, selectedVertexCount: 0 })).toBe(
      "clearSelection",
    );
  });

  it("an arrow moves 2 screen px, Shift ten times that, at any zoom", () => {
    expect(nudgeDelta("ArrowRight", false, 1)).toEqual([2, 0]);
    expect(nudgeDelta("ArrowLeft", true, 1)).toEqual([-20, 0]);
    expect(nudgeDelta("ArrowUp", false, 2)).toEqual([0, -1]);
    expect(nudgeDelta("ArrowDown", false, 0.5)).toEqual([0, 4]);
    expect(nudgeDelta("a", false, 1)).toBeNull();
  });

  it("an arrow always moves at least 1 image px, Shift at least 10", () => {
    expect(nudgeDelta("ArrowRight", false, 8)).toEqual([1, 0]);
    expect(nudgeDelta("ArrowLeft", false, 8)).toEqual([-1, 0]);
    expect(nudgeDelta("ArrowDown", true, 8)).toEqual([0, 10]);
    expect(nudgeDelta("ArrowUp", true, 8)).toEqual([0, -10]);
  });

  it("translates whole outlines or only the chosen vertices", () => {
    expect(
      translatePoints(
        [
          [0, 0],
          [10, 5],
        ],
        [2.4, -1],
      ),
    ).toEqual([
      [2, -1],
      [12, 4],
    ]);
    expect(
      translateVertices(
        [
          [0, 0],
          [10, 0],
          [10, 10],
        ],
        [1],
        [5, 5],
      ),
    ).toEqual([
      [0, 0],
      [15, 5],
      [10, 10],
    ]);
  });
});
