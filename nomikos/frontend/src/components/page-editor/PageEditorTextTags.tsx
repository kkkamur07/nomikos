import type { KeyboardEvent } from "react";

import type { LineResponse } from "../../api/client";
import { withoutDeletedTags } from "./hooks/useTags";
import { PageEditorTagPicker, tagColour } from "./PageEditorTagPicker";
import { useTagsContext } from "./tagsContext";
import {
  spanRuns,
  spansAt,
  utf16ToCodePoint,
  type TextSpan,
} from "./textSpans";

/** A selection in a text box, in code points of its text. */
export type CodePointSelection = { start: number; end: number };

const NO_SPANS: TextSpan[] = [];

/** The inline tags stored on a line's Ground truth text. */
export function groundTruthSpans(line: LineResponse | null): TextSpan[] {
  const row = line?.line_transcriptions.find(
    (transcription) => transcription.transcription_kind === "ground_truth",
  );
  return row?.text_tags ?? NO_SPANS;
}

/** Same spans in the same order. */
export function sameSpans(left: TextSpan[], right: TextSpan[]): boolean {
  return (
    left.length === right.length &&
    left.every(
      (span, index) =>
        span.tag_id === right[index].tag_id &&
        span.offset === right[index].offset &&
        span.length === right[index].length,
    )
  );
}

/** Ctrl+K, or Cmd+K on a Mac: tag the selected letters. */
export function isTagShortcut(event: KeyboardEvent<HTMLElement>): boolean {
  if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) {
    return false;
  }
  return event.code === "KeyK" || event.key.toLowerCase() === "k";
}

export const TAG_SHORTCUT_LABEL = "Ctrl/⌘+K";

/** The selection of a text box, converted to code points of its value. */
export function textareaSelection(
  element: HTMLTextAreaElement,
): CodePointSelection {
  const text = element.value;
  return {
    start: utf16ToCodePoint(text, element.selectionStart ?? 0),
    end: utf16ToCodePoint(text, element.selectionEnd ?? 0),
  };
}

/**
 * The text again, every tagged run underlined in its tag's colour. Rendered
 * in a mirror whose letters are transparent, so only the underline shows
 * under the text box's own letters. A run under two or more tags gets a
 * double line in the first tag's colour.
 */
export function TagUnderlines({
  text,
  spans,
}: {
  text: string;
  spans: TextSpan[];
}) {
  const { byId, deleted } = useTagsContext();
  const live = withoutDeletedTags(spans, deleted) ?? spans;
  if (live.length === 0) return <>{text}</>;
  return (
    <>
      {spanRuns(text, live).map((run) =>
        run.spans.length === 0 ? (
          run.text
        ) : (
          <span
            key={run.start}
            className={
              run.spans.length > 1
                ? "pe-tag-run pe-tag-run--stacked"
                : "pe-tag-run"
            }
            data-tags={run.spans
              .map((span) => byId.get(span.tag_id)?.name ?? "")
              .join(", ")}
            style={{
              textDecorationColor: tagColour(byId.get(run.spans[0].tag_id)),
            }}
          >
            {run.text}
          </span>
        ),
      )}
    </>
  );
}

type TextTagBarProps = {
  spans: TextSpan[];
  /** The text box's selection, or null when it has none to speak of. */
  selection: CodePointSelection | null;
  pickerOpen: boolean;
  onPickerOpenChange: (open: boolean) => void;
  onApply: (tagId: string) => void;
  onRemove: (span: TextSpan) => void;
  /** Open the picker's list upward, for a bar at the bottom of the screen. */
  openUpward?: boolean;
};

/**
 * One line under a text box, shown only when there is something to say: the
 * tags under the caret, each with a remove button, and "Tag" while letters
 * are selected (or the picker itself, once asked for).
 */
export function TextTagBar({
  spans,
  selection,
  pickerOpen,
  onPickerOpenChange,
  onApply,
  onRemove,
  openUpward = false,
}: TextTagBarProps) {
  const tags = useTagsContext();
  if (!tags.enabled) return null;
  const live = withoutDeletedTags(spans, tags.deleted) ?? spans;
  const here = selection ? spansAt(live, selection.start) : [];
  const ranged = selection !== null && selection.end > selection.start;
  if (here.length === 0 && !ranged && !pickerOpen) return null;
  return (
    <div className="pe-tag-bar" aria-label="Text tags">
      {here.map((span) => {
        const tag = tags.byId.get(span.tag_id);
        const name = tag?.name ?? "Unknown tag";
        return (
          <span
            key={`${span.tag_id}:${span.offset}:${span.length}`}
            className="pe-tag-chip"
          >
            <i
              className="pe-tag-dot"
              aria-hidden="true"
              style={{ background: tagColour(tag) }}
            />
            {name}
            <button
              type="button"
              aria-label={`Remove tag ${name}`}
              title="Remove this tag"
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => onRemove(span)}
            >
              ×
            </button>
          </span>
        );
      })}
      {pickerOpen ? (
        <PageEditorTagPicker
          kind="text"
          tags={tags.text}
          value={null}
          onSelect={(tagId) => {
            onPickerOpenChange(false);
            if (tagId) onApply(tagId);
          }}
          onCreate={tags.ensureTag}
          onRename={tags.renameTag}
          onDelete={tags.deleteTag}
          ariaLabel="Tag the selected text"
          placeholder="Tag selection"
          autoFocus
          defaultOpen
          openUpward={openUpward}
          onDismiss={() => onPickerOpenChange(false)}
        />
      ) : ranged ? (
        <button
          type="button"
          className="pe-tag-bar__add"
          title={`Tag the selected letters (${TAG_SHORTCUT_LABEL})`}
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => onPickerOpenChange(true)}
        >
          + Tag
        </button>
      ) : null}
    </div>
  );
}
