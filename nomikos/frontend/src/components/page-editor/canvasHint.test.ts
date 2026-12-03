import { describe, expect, it } from "vitest";

import type { LineResponse } from "../../api/client";
import { canvasHintFor, type CanvasHintState } from "./canvasHint";

function segment(groundTruth: string | null): LineResponse {
  return {
    id: "S",
    part_id: "part-1",
    block_id: null,
    order: 0,
    kind: "polygon",
    points: [],
    baseline: null,
    mask: null,
    source: "machine",
    source_metadata: null,
    kraken_ceiling: null,
    manual_geometry: false,
    created_at: "2026-06-16T10:00:00Z",
    line_transcriptions: groundTruth
      ? [
          {
            id: "lt-1",
            transcription_id: "gt",
            transcription_kind: "ground_truth",
            text: groundTruth,
            confidence: null,
          },
        ]
      : [],
  };
}

const IDLE: CanvasHintState = {
  partLoading: false,
  partIndex: 3,
  processingLabel: null,
  drawMode: "none",
  draftPointCount: 0,
  selectedSegment: null,
  selectedSegmentNumber: null,
};

describe("canvasHintFor", () => {
  it.each<[string, Partial<CanvasHintState>, string]>([
    ["a page turn", { partLoading: true }, "Loading page 3…"],
    [
      "a page turn before the index is known",
      { partLoading: true, partIndex: null },
      "Loading page…",
    ],
    [
      "a running job, over any tool",
      { processingLabel: "Segmentation in progress", drawMode: "polygon" },
      "Segmentation in progress…",
    ],
    [
      "an empty polygon",
      { drawMode: "polygon" },
      "Polygon: click to place the first corner · hold Space to pan",
    ],
    [
      "a one-point polygon",
      { drawMode: "polygon", draftPointCount: 1 },
      "Polygon: 1 point · click to add · double-click or Enter to finish",
    ],
    [
      "a three-point polygon",
      { drawMode: "polygon", draftPointCount: 3 },
      "Polygon: 3 points · click to add · double-click or Enter to finish",
    ],
    [
      "the rectangle tool",
      { drawMode: "rectangle" },
      "Rectangle: drag to draw a segment · hold Space to pan",
    ],
    [
      "nothing selected",
      {},
      "Click or drag to select · Shift adds · Space+drag to pan · scroll to zoom · ? for shortcuts",
    ],
    [
      "point level with nothing picked",
      {
        selectedSegment: segment(null),
        selectedSegmentNumber: 4,
        pointLevel: true,
      },
      "Segment 4 · click or drag to select points · click an edge to add one",
    ],
    [
      "point level with one point picked",
      {
        selectedSegment: segment(null),
        selectedSegmentNumber: 4,
        pointLevel: true,
        selectedVertexCount: 1,
      },
      "Segment 4 · 1 point selected · drag or arrows move · Delete removes",
    ],
    [
      "point level with three points picked",
      {
        selectedSegment: segment(null),
        selectedSegmentNumber: 4,
        pointLevel: true,
        selectedVertexCount: 3,
      },
      "Segment 4 · 3 points selected · drag or arrows move · Delete removes",
    ],
    [
      "a group",
      {
        selectedSegment: segment(null),
        selectedSegmentNumber: 4,
        groupSize: 3,
      },
      "3 segments selected · drag or arrows move · M merges · Delete removes",
    ],
    [
      "an unpaired segment",
      { selectedSegment: segment(null), selectedSegmentNumber: 4 },
      "Segment 4 unpaired · drag or arrows move · double-click to edit points",
    ],
    [
      "a paired segment",
      { selectedSegment: segment("λόγος"), selectedSegmentNumber: 4 },
      "Segment 4 paired · drag or arrows move · double-click to edit points",
    ],
  ])("describes %s", (_case, overrides, hint) => {
    expect(canvasHintFor({ ...IDLE, ...overrides })).toBe(hint);
  });
});
