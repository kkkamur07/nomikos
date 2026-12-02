/**
 * Picking several segments at once, which the canvas could not do before.
 *
 * The editor already has exactly one selected segment and a great deal hangs
 * off it: the transcription strip, pairing, per-segment OCR, delete, vertex
 * editing. None of that means anything for a group, so this does not replace
 * it. A plain click still selects one segment and clears the group; a
 * shift-click or cmd/ctrl-click builds the group instead, and the anchor
 * follows the last segment added so the strip keeps showing something real.
 *
 * A group of one is not a group. Collapsing it back to an empty list is what
 * makes "is a merge on offer?" a length test rather than a length test plus a
 * special case, and it means shift-clicking a segment twice leaves the editor
 * exactly as an ordinary click would have.
 */

import type { LinePoint } from "../../api/client";

/** The cap the server enforces; the canvas refuses earlier so it can say why. */
export const MAX_MERGE_SEGMENTS = 20;

/**
 * The largest group a box can build. Merge still stops at its own cap; this
 * one is the bulk delete's, which the server enforces the same way.
 */
export const MAX_GROUP_SEGMENTS = 500;

export type SegmentSelection = {
  /** The one segment everything single-selection already keys off. */
  anchorId: string | null;
  /** Two or more segments picked for a group action, or empty. */
  groupIds: string[];
};

export const EMPTY_SELECTION: SegmentSelection = {
  anchorId: null,
  groupIds: [],
};

/** Shift, cmd or ctrl: whichever the platform's muscle memory reaches for. */
export function isAdditiveClick(event: {
  shiftKey: boolean;
  metaKey: boolean;
  ctrlKey: boolean;
}): boolean {
  return event.shiftKey || event.metaKey || event.ctrlKey;
}

export function selectionAfterClick(
  current: SegmentSelection,
  lineId: string,
  additive: boolean,
): SegmentSelection {
  if (!additive) return { anchorId: lineId, groupIds: [] };

  // The first additive click has to pull the already-selected segment in with
  // it, or shift-clicking a neighbour would silently start a group of one and
  // throw away the segment the user was looking at.
  const base =
    current.groupIds.length > 0
      ? current.groupIds
      : current.anchorId
        ? [current.anchorId]
        : [];
  const next = base.includes(lineId)
    ? base.filter((id) => id !== lineId)
    : [...base, lineId];

  if (next.length <= 1) {
    return { anchorId: next[0] ?? null, groupIds: [] };
  }
  return { anchorId: next[next.length - 1], groupIds: next };
}

/**
 * Drop group members that are no longer on the page.
 *
 * A merge, a delete or a re-segment replaces the line list, and a group still
 * naming rows that are gone would send the server ids it answers 404 to. What
 * is left of a group of one is not a group, so it comes back empty.
 */
export function prunedGroup(
  groupIds: string[],
  availableIds: Iterable<string>,
): string[] {
  const available = new Set(availableIds);
  const kept = groupIds.filter((id) => available.has(id));
  if (kept.length === groupIds.length) return groupIds;
  return kept.length > 1 ? kept : [];
}

/** Group ids back in the order they sit on the page, which is how a merge reads. */
export function inPageOrder(
  groupIds: string[],
  pageIds: readonly string[],
): string[] {
  const chosen = new Set(groupIds);
  return pageIds.filter((id) => chosen.has(id));
}

/** Two page points as an axis-aligned box, whichever way it was dragged. */
export type SelectionBox = {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
};

export function boxFromCorners(a: LinePoint, b: LinePoint): SelectionBox {
  return {
    minX: Math.min(a[0], b[0]),
    minY: Math.min(a[1], b[1]),
    maxX: Math.max(a[0], b[0]),
    maxY: Math.max(a[1], b[1]),
  };
}

export function pointInBox(point: LinePoint, box: SelectionBox): boolean {
  return (
    point[0] >= box.minX &&
    point[0] <= box.maxX &&
    point[1] >= box.minY &&
    point[1] <= box.maxY
  );
}

/** Even-odd ray cast; a point on an edge may land either way. */
function pointInPolygon(point: LinePoint, polygon: LinePoint[]): boolean {
  const [x, y] = point;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const [xi, yi] = polygon[i];
    const [xj, yj] = polygon[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function cross(o: LinePoint, a: LinePoint, b: LinePoint): number {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

function onSegment(p: LinePoint, q: LinePoint, r: LinePoint): boolean {
  return (
    Math.min(p[0], r[0]) <= q[0] &&
    q[0] <= Math.max(p[0], r[0]) &&
    Math.min(p[1], r[1]) <= q[1] &&
    q[1] <= Math.max(p[1], r[1])
  );
}

function segmentsCross(
  a: LinePoint,
  b: LinePoint,
  c: LinePoint,
  d: LinePoint,
): boolean {
  const d1 = cross(c, d, a);
  const d2 = cross(c, d, b);
  const d3 = cross(a, b, c);
  const d4 = cross(a, b, d);
  if (
    ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
    ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))
  ) {
    return true;
  }
  return (
    (d1 === 0 && onSegment(c, a, d)) ||
    (d2 === 0 && onSegment(c, b, d)) ||
    (d3 === 0 && onSegment(a, c, b)) ||
    (d4 === 0 && onSegment(a, d, b))
  );
}

/**
 * Whether a polygon touches a box: a vertex inside the box, a box corner
 * inside the polygon, or an edge crossing a box edge.
 */
export function polygonIntersectsBox(
  points: LinePoint[],
  box: SelectionBox,
): boolean {
  if (points.length === 0) return false;
  if (points.some((point) => pointInBox(point, box))) return true;
  const corners: LinePoint[] = [
    [box.minX, box.minY],
    [box.maxX, box.minY],
    [box.maxX, box.maxY],
    [box.minX, box.maxY],
  ];
  if (points.length >= 3 && corners.some((c) => pointInPolygon(c, points))) {
    return true;
  }
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    for (let k = 0; k < 4; k += 1) {
      if (segmentsCross(a, b, corners[k], corners[(k + 1) % 4])) return true;
    }
  }
  return false;
}

/** The ids, in the order given, of every segment the box touches. */
export function segmentIdsInBox(
  segments: readonly { id: string; points: LinePoint[] }[],
  box: SelectionBox,
): string[] {
  return segments
    .filter((segment) => polygonIntersectsBox(segment.points, box))
    .map((segment) => segment.id);
}

/**
 * A box adds to the selection, never replaces it, and keeps the anchor the
 * strip is showing when it can. Capped at MAX_GROUP_SEGMENTS.
 */
export function selectionAfterBox(
  current: SegmentSelection,
  boxedIds: readonly string[],
): SegmentSelection {
  const base =
    current.groupIds.length > 0
      ? current.groupIds
      : current.anchorId
        ? [current.anchorId]
        : [];
  const seen = new Set(base);
  const next = [...base];
  for (const id of boxedIds) {
    if (next.length >= MAX_GROUP_SEGMENTS) break;
    if (seen.has(id)) continue;
    seen.add(id);
    next.push(id);
  }
  if (next.length <= 1) return { anchorId: next[0] ?? null, groupIds: [] };
  const anchorId =
    current.anchorId && seen.has(current.anchorId) ? current.anchorId : next[0];
  return { anchorId, groupIds: next };
}

/** Indices of the vertices inside the box. */
export function vertexIndicesInBox(
  points: readonly LinePoint[],
  box: SelectionBox,
): number[] {
  const indices: number[] = [];
  points.forEach((point, index) => {
    if (pointInBox(point, box)) indices.push(index);
  });
  return indices;
}

/** The polygon without those vertices, or null when fewer than 3 would stay. */
export function withoutVertices(
  points: readonly LinePoint[],
  indices: readonly number[],
): LinePoint[] | null {
  const drop = new Set(indices);
  const kept = points.filter((_, index) => !drop.has(index));
  return kept.length >= 3 ? kept : null;
}
