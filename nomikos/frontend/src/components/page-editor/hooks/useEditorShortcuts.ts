import type { LinePoint } from "../../../api/client";
import { useKeyboardShortcuts } from "../../../hooks/useKeyboardShortcuts";
import type { DrawTool } from "../PageEditorCanvasIsland";
import { nudgeDelta } from "../segmentSelection";

type EditorShortcutsInput = {
  selectedSegmentId: string | null;
  selectedLineId: string | null;
  /** Point level: the gestures and Delete are about the box's vertices. */
  pointLevel: boolean;
  /** Vertices picked at point level. */
  selectedVertexCount: number;
  /** Segments in the group (0 when there is no group). */
  segmentGroupSize: number;
  onPickDrawMode: (mode: DrawTool) => void;
  /** V: back to the Select tool, keeping the selection. */
  onSelectTool: () => void;
  /** Exactly one segment selected, so the Cut tool has something to cut. */
  canCut: boolean;
  onRemoveSelectedVertices: () => void;
  onDeleteSelection: () => void;
  /** Deletes the whole group in one request. */
  onDeleteGroup: () => void;
  onEscape: () => void;
  /** Merge the selected segments; undefined while fewer than two are picked. */
  onMerge: (() => void) | undefined;
  onSelectAll: () => void;
  /** Something is picked that the arrow keys can move. */
  canNudge: boolean;
  /** Move the selection by an offset in page coordinates. */
  onNudge: (delta: LinePoint) => void;
  /** The canvas zoom now, so a nudge is the same distance on screen. */
  getZoomLevel: () => number;
  onUndo: () => void;
  onRedo: () => void;
  /** Whether a drawn polygon has enough corners for Enter to finish it. */
  canCompletePolygon: boolean;
  onCompletePolygon: () => void;
  onPreviousPage: (() => void) | undefined;
  onNextPage: (() => void) | undefined;
};

/**
 * What Delete removes: a group of segments first; at point level the picked
 * vertices (or nothing); else the selected Segment or baseline, else nothing
 * (the key stays the browser's).
 */
export function deleteHandler({
  selectedSegmentId,
  selectedLineId,
  pointLevel,
  selectedVertexCount,
  segmentGroupSize,
  onRemoveSelectedVertices,
  onDeleteSelection,
  onDeleteGroup,
}: EditorShortcutsInput): (() => void) | undefined {
  if (segmentGroupSize >= 2) return onDeleteGroup;
  if (pointLevel) {
    return selectedVertexCount > 0 ? onRemoveSelectedVertices : undefined;
  }
  if (selectedSegmentId || selectedLineId) return onDeleteSelection;
  return undefined;
}

/** The page editor's keyboard map. */
export function useEditorShortcuts(input: EditorShortcutsInput) {
  useKeyboardShortcuts({
    onDrawBox: () => input.onPickDrawMode("rectangle"),
    onDrawPolygon: () => input.onPickDrawMode("polygon"),
    onSelectTool: input.onSelectTool,
    onCut: input.canCut ? () => input.onPickDrawMode("cut") : undefined,
    onDelete: deleteHandler(input),
    onEscape: input.onEscape,
    onMerge: input.onMerge,
    onSelectAll: input.onSelectAll,
    onNudge: input.canNudge
      ? (key, shift) => {
          const delta = nudgeDelta(key, shift, input.getZoomLevel());
          if (delta) input.onNudge(delta);
        }
      : undefined,
    onUndo: input.onUndo,
    onRedo: input.onRedo,
    onEnter: input.canCompletePolygon ? input.onCompletePolygon : undefined,
    onPreviousPage: input.onPreviousPage,
    onNextPage: input.onNextPage,
  });
}
