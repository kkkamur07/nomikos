import {
  useState,
  type CSSProperties,
  type DragEvent,
  type KeyboardEvent,
} from "react";

const DRAG_MIME = "text/plain";

/**
 * Detects Alt+ArrowUp / Alt+ArrowDown for keyboard line reordering when focus
 * is inside a transcript row's text area.
 */
export function lineReorderDirectionFromKey(
  event: Pick<
    KeyboardEvent,
    "key" | "altKey" | "ctrlKey" | "metaKey" | "shiftKey"
  >,
): "up" | "down" | null {
  if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
    return null;
  }
  if (event.key === "ArrowUp") return "up";
  if (event.key === "ArrowDown") return "down";
  return null;
}

export type LineReorderControlsProps = {
  lineId: string;
  /** 0-based index of this line in reading order. */
  index: number;
  /** Total number of lines on the page. */
  total: number;
  /** 1-based display number shown in aria-labels (defaults to index + 1). */
  lineNumber?: number;
  disabled?: boolean;
  /** Move this line one slot up or down. */
  onMove: (lineId: string, direction: "up" | "down") => void;
  /** Optional jump to an explicit 0-based index (drag-and-drop, Home/End). */
  onMoveToIndex?: (lineId: string, targetIndex: number) => void;
  /** Optional drag lifecycle callbacks for parent row drop indicators. */
  onDragStartLine?: (lineId: string, index: number) => void;
  onDragOverLine?: (lineId: string, index: number) => void;
  onDropOnLine?: (sourceLineId: string, targetIndex: number) => void;
  onDragEndLine?: () => void;
};

const GROUP_STYLE: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  gap: 2,
  flexShrink: 0,
};

const HANDLE_STYLE: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  width: 20,
  height: 22,
  padding: 0,
  border: "none",
  borderRadius: 4,
  background: "transparent",
  color: "var(--text-3, #6b6b6b)",
  cursor: "grab",
  fontSize: "0.75rem",
  lineHeight: 1,
  userSelect: "none",
};

const BUTTON_STYLE: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  width: 20,
  height: 22,
  padding: 0,
  border: "1px solid transparent",
  borderRadius: 4,
  background: "transparent",
  color: "var(--text-2, #4b5563)",
  cursor: "pointer",
  fontSize: "0.75rem",
  lineHeight: 1,
};

/**
 * Self-contained reorder controls for a single transcript line:
 * a draggable grip handle with keyboard reordering (ArrowUp/ArrowDown/Home/End)
 * plus explicit Move Up / Move Down buttons.
 *
 * Ready to drop directly into ``PageEditorTranscriptEditor`` rows.
 */
export function LineReorderControls({
  lineId,
  index,
  total,
  lineNumber = index + 1,
  disabled = false,
  onMove,
  onMoveToIndex,
  onDragStartLine,
  onDragOverLine,
  onDropOnLine,
  onDragEndLine,
}: LineReorderControlsProps) {
  const [dragOver, setDragOver] = useState(false);
  const atTop = index <= 0;
  const atBottom = index >= total - 1;

  function handleHandleKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (disabled) return;
    if (event.key === "ArrowUp") {
      event.preventDefault();
      event.stopPropagation();
      if (!atTop) onMove(lineId, "up");
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      event.stopPropagation();
      if (!atBottom) onMove(lineId, "down");
      return;
    }
    if (event.key === "Home" && onMoveToIndex) {
      event.preventDefault();
      event.stopPropagation();
      if (!atTop) onMoveToIndex(lineId, 0);
      return;
    }
    if (event.key === "End" && onMoveToIndex) {
      event.preventDefault();
      event.stopPropagation();
      if (!atBottom) onMoveToIndex(lineId, total - 1);
    }
  }

  function handleDragStart(event: DragEvent<HTMLButtonElement>) {
    if (disabled) {
      event.preventDefault();
      return;
    }
    event.dataTransfer?.setData(DRAG_MIME, lineId);
    if (event.dataTransfer) event.dataTransfer.effectAllowed = "move";
    onDragStartLine?.(lineId, index);
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>) {
    if (disabled) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
    setDragOver(true);
    onDragOverLine?.(lineId, index);
  }

  function handleDragLeave() {
    setDragOver(false);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    setDragOver(false);
    if (disabled) return;
    event.preventDefault();
    const sourceLineId = event.dataTransfer?.getData(DRAG_MIME);
    if (!sourceLineId || sourceLineId === lineId) return;
    if (onDropOnLine) {
      onDropOnLine(sourceLineId, index);
    } else {
      onMoveToIndex?.(sourceLineId, index);
    }
  }

  function handleDragEnd() {
    setDragOver(false);
    onDragEndLine?.();
  }

  return (
    <div
      className={`pe-line-reorder${dragOver ? " is-drag-over" : ""}`}
      role="group"
      aria-label={`Reorder line ${lineNumber}`}
      style={GROUP_STYLE}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <button
        type="button"
        className="pe-line-reorder__handle"
        draggable={!disabled && total > 1}
        disabled={disabled || total <= 1}
        aria-label={`Drag to reorder line ${lineNumber}`}
        title="Drag or press Up/Down to reorder"
        style={{
          ...HANDLE_STYLE,
          cursor: disabled || total <= 1 ? "default" : "grab",
          opacity: disabled || total <= 1 ? 0.4 : 1,
        }}
        onDragStart={handleDragStart}
        onDragEnd={handleDragEnd}
        onKeyDown={handleHandleKeyDown}
      >
        <span aria-hidden="true">⋮⋮</span>
      </button>
      <button
        type="button"
        className="pe-line-reorder__btn"
        disabled={disabled || atTop}
        aria-label={`Move line ${lineNumber} up`}
        title="Move line up"
        style={{
          ...BUTTON_STYLE,
          opacity: disabled || atTop ? 0.35 : 1,
          cursor: disabled || atTop ? "default" : "pointer",
        }}
        onClick={() => onMove(lineId, "up")}
      >
        <span aria-hidden="true">↑</span>
      </button>
      <button
        type="button"
        className="pe-line-reorder__btn"
        disabled={disabled || atBottom}
        aria-label={`Move line ${lineNumber} down`}
        title="Move line down"
        style={{
          ...BUTTON_STYLE,
          opacity: disabled || atBottom ? 0.35 : 1,
          cursor: disabled || atBottom ? "default" : "pointer",
        }}
        onClick={() => onMove(lineId, "down")}
      >
        <span aria-hidden="true">↓</span>
      </button>
    </div>
  );
}
