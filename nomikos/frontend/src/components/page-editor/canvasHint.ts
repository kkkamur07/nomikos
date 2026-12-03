import type { LineResponse } from "../../api/client";
import { segmentHasGroundTruth } from "./hooks/utils";
import type { DrawTool } from "./PageEditorCanvasIsland";

export type DrawMode = "none" | DrawTool;

export type CanvasHintState = {
  partLoading: boolean;
  /** 1-based page number, or null before the page is known. */
  partIndex: number | null;
  processingLabel: string | null;
  drawMode: DrawMode;
  draftPointCount: number;
  selectedSegment: LineResponse | null;
  selectedSegmentNumber: number | null;
  /** Point level: the selected box's vertices are what gestures pick. */
  pointLevel?: boolean;
  /** Vertices picked at point level. */
  selectedVertexCount?: number;
  /** Boxes in the group (0 when one or none is selected). */
  groupSize?: number;
};

function polygonHint(pointCount: number): string {
  if (pointCount === 0) {
    return "Polygon: click to place the first corner · hold Space to pan";
  }
  return `Polygon: ${pointCount} point${pointCount === 1 ? "" : "s"} · click to add · double-click or Enter to finish`;
}

/**
 * The one line under the canvas that says what a click will do now. A page
 * turn keeps the editor on screen, so this is also where it says the next
 * page's Segments are still on their way.
 */
export function canvasHintFor(state: CanvasHintState): string {
  if (state.partLoading) {
    return state.partIndex
      ? `Loading page ${state.partIndex}…`
      : "Loading page…";
  }
  if (state.processingLabel) return `${state.processingLabel}…`;
  if (state.drawMode === "polygon") return polygonHint(state.draftPointCount);
  if (state.drawMode === "rectangle") {
    return "Rectangle: drag to draw a segment · hold Space to pan";
  }
  if (state.drawMode === "cut") {
    return "Cut: drag a line across the selected segment · Esc cancels";
  }
  if (state.drawMode === "region") {
    return "Region: drag around a folio or column · the segments inside join it";
  }
  if (state.pointLevel) {
    const picked = state.selectedVertexCount ?? 0;
    if (picked > 0) {
      return `Segment ${state.selectedSegmentNumber} · ${picked} point${picked === 1 ? "" : "s"} selected · drag or arrows move · Delete removes`;
    }
    return `Segment ${state.selectedSegmentNumber} · click or drag to select points · click an edge to add one`;
  }
  const groupSize = state.groupSize ?? 0;
  if (groupSize >= 2) {
    return `${groupSize} segments selected · drag or arrows move · M merges · Delete removes`;
  }
  const segment = state.selectedSegment;
  if (!segment) {
    return "Click or drag to select · Shift adds · Space+drag to pan · scroll to zoom · ? for shortcuts";
  }
  const pairing = segmentHasGroundTruth(segment) ? "paired" : "unpaired";
  return `Segment ${state.selectedSegmentNumber} ${pairing} · drag or arrows move · double-click to edit points`;
}
