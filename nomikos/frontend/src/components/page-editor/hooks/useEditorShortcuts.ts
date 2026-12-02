import { useKeyboardShortcuts } from "../../../hooks/useKeyboardShortcuts";
import type { DrawTool } from "../PageEditorCanvasIsland";

type EditorShortcutsInput = {
  selectedSegmentId: string | null;
  selectedLineId: string | null;
  selectedVertexIndex: number | null;
  /** Vertices a box picked on the selected segment. */
  selectedVertexCount: number;
  /** Segments in the group (0 when there is no group). */
  segmentGroupSize: number;
  onPickDrawMode: (mode: DrawTool) => void;
  /** Exactly one segment selected, so the Cut tool has something to cut. */
  canCut: boolean;
  onRemoveSelectedVertex: () => void;
  onRemoveSelectedVertices: () => void;
  onDeleteSelection: () => void;
  /** Deletes the whole group in one request. */
  onDeleteGroup: () => void;
  onEscape: () => void;
  /** Merge the selected segments; undefined while fewer than two are picked. */
  onMerge: (() => void) | undefined;
  onUndo: () => void;
  onRedo: () => void;
  /** Whether a drawn polygon has enough corners for Enter to finish it. */
  canCompletePolygon: boolean;
  onCompletePolygon: () => void;
  onPreviousPage: (() => void) | undefined;
  onNextPage: (() => void) | undefined;
};

/**
 * What Delete removes: a group of segments first, then the box-selected
 * vertices or the one selected vertex of the selected Segment, then the
 * selected Segment or baseline, else nothing (the key stays the browser's).
 */
export function deleteHandler({
  selectedSegmentId,
  selectedLineId,
  selectedVertexIndex,
  selectedVertexCount,
  segmentGroupSize,
  onRemoveSelectedVertex,
  onRemoveSelectedVertices,
  onDeleteSelection,
  onDeleteGroup,
}: EditorShortcutsInput): (() => void) | undefined {
  if (segmentGroupSize >= 2) return onDeleteGroup;
  if (selectedSegmentId && selectedVertexCount > 0) {
    return onRemoveSelectedVertices;
  }
  if (selectedSegmentId && selectedVertexIndex !== null) {
    return onRemoveSelectedVertex;
  }
  if (selectedSegmentId || selectedLineId) return onDeleteSelection;
  return undefined;
}

/** The page editor's keyboard map. */
export function useEditorShortcuts(input: EditorShortcutsInput) {
  useKeyboardShortcuts({
    onDrawBox: () => input.onPickDrawMode("rectangle"),
    onDrawPolygon: () => input.onPickDrawMode("polygon"),
    onCut: input.canCut ? () => input.onPickDrawMode("cut") : undefined,
    onDelete: deleteHandler(input),
    onEscape: input.onEscape,
    onMerge: input.onMerge,
    onUndo: input.onUndo,
    onRedo: input.onRedo,
    onEnter: input.canCompletePolygon ? input.onCompletePolygon : undefined,
    onPreviousPage: input.onPreviousPage,
    onNextPage: input.onNextPage,
  });
}
