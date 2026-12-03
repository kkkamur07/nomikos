import { useLayoutEffect, useRef, type KeyboardEvent } from "react";
import type { LineTranscriptionResponse } from "../../api/client";
import { dominantScript, textDirection } from "../../utils/scriptDirection";
import { CharacterConfidenceText } from "./CharacterConfidenceText";
import {
  caretAfterFirstLowConfidence,
  characterConfidencesForTranscription,
} from "./characterConfidence";
import {
  TagUnderlines,
  textareaSelection,
  type CodePointSelection,
} from "./PageEditorTextTags";
import {
  caretSplitsText,
  isSplitChord,
  PAGE_EDITOR_SHORTCUTS,
  SPLIT_ARIA_KEYSHORTCUTS,
} from "./pageEditorShortcuts";
import type { TextSpan } from "./textSpans";
import { markLineTextBaseline } from "./lineTextUndo";
import { joinCaret } from "./lineJoin";

/** Put the caret before ``tail`` once the box shows ``segmentId``'s text. */
export type StripCaretRequest = { segmentId: string; tail: string };

type StripEditBoxProps = {
  segmentId: string | null;
  draft: string;
  /** The model reading on offer; coloured only while the box holds it. */
  modelReading: LineTranscriptionResponse | null;
  showsModelReading: boolean;
  ariaLabel: string;
  disabled: boolean;
  onChange: (value: string) => void;
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void;
  /** Inline tags of the draft, underlined in the mirror (code points). */
  spans?: TextSpan[];
  /** The textarea's selection, in code points, whenever it changes. */
  onSelectionChange?: (selection: CodePointSelection) => void;
  /** Cmd/Ctrl+Shift+Enter: split the line at the caret, with the box's text. */
  onSplitAtCaret?: (offset: number, text: string) => void;
  /** Backspace at the very start (no selection), with the box's text. */
  onJoinWithPrevious?: (text: string) => void;
  /** A joined line's caret, placed once; a new object asks again. */
  caretRequest?: StripCaretRequest | null;
  /** A join is out: no typing, split or second join until it settles. */
  busy?: boolean;
};

/**
 * The strip's one text box. While it holds the model's reading untouched, a
 * mirror stacked behind the transparent textarea tints each letter by the
 * model's confidence. The mirror copies the textarea's box, font and wrapping
 * and follows its scroll, so a tint stays under its letter; it renders nothing
 * once the text is the researcher's. Both layers take the bundled script font
 * the same way (``script-text`` plus ``data-script``, see
 * styles/script-fonts.css), so a font choice on the page moves them together.
 * Once the text is the researcher's, the same mirror underlines its inline
 * tags in their colours.
 */
export function StripEditBox({
  segmentId,
  draft,
  modelReading,
  showsModelReading,
  ariaLabel,
  disabled,
  onChange,
  onKeyDown,
  spans,
  onSelectionChange,
  onSplitAtCaret,
  onJoinWithPrevious,
  caretRequest = null,
  busy = false,
}: StripEditBoxProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  // What the researcher last typed. A draft that differs came from outside
  // (another line opened, a save reloaded it), so it has no typing to undo.
  const typedRef = useRef<string | null>(null);
  const placedCaretRef = useRef<StripCaretRequest | null>(null);
  const mirrorRef = useRef<HTMLDivElement>(null);
  const coloured = showsModelReading && modelReading !== null;
  const direction = textDirection(draft);
  // The script follows the text as typed, like a transcript row; an empty box
  // takes the model reading's, so the caret font matches what comes next.
  const script =
    dominantScript(draft) ?? dominantScript(modelReading?.text ?? "");
  const scriptAttribute = script ?? undefined;

  function syncScroll() {
    const textarea = textareaRef.current;
    const mirror = mirrorRef.current;
    if (!textarea || !mirror) return;
    mirror.scrollTop = textarea.scrollTop;
    mirror.scrollLeft = textarea.scrollLeft;
  }

  // A newly opened line holding the model reading puts the caret after its
  // first weak letter. This moves the selection only: focus stays where the
  // researcher left it, and a box that already has focus (after Cmd+Enter)
  // is ready to type into.
  const modelText = coloured ? modelReading.text : null;
  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea || modelText === null || !modelReading) return;
    const caret = caretAfterFirstLowConfidence(modelReading);
    textarea.setSelectionRange(caret, caret);
    textarea.scrollTop = 0;
    syncScroll();
    // Runs per opened line and per new reading, not per keystroke.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segmentId, modelText]);

  useLayoutEffect(() => {
    if (draft !== typedRef.current) {
      markLineTextBaseline(textareaRef.current, draft);
    }
  }, [draft]);

  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea || !caretRequest || placedCaretRef.current === caretRequest)
      return;
    if (caretRequest.segmentId !== segmentId) return;
    placedCaretRef.current = caretRequest;
    const caret = joinCaret(draft, caretRequest.tail);
    textarea.focus({ preventScroll: true });
    textarea.setSelectionRange(caret, caret);
  }, [caretRequest, segmentId, draft]);

  return (
    <div
      className={
        showsModelReading
          ? "pe-strip__edit-box pe-strip__edit-box--model"
          : "pe-strip__edit-box"
      }
    >
      <div
        ref={mirrorRef}
        className="pe-strip__mirror script-text"
        aria-hidden="true"
        dir={direction}
        data-script={scriptAttribute}
        data-testid="strip-edit-mirror"
      >
        {coloured && (
          <CharacterConfidenceText
            characterConfidences={characterConfidencesForTranscription(
              modelReading,
            )}
            ariaLabel=""
          />
        )}
        {!coloured && spans && spans.length > 0 ? (
          <TagUnderlines text={draft} spans={spans} />
        ) : null}
        {/* Keeps a trailing newline's line box, as the textarea has one. */}{" "}
      </div>
      <textarea
        ref={textareaRef}
        className="pe-strip__edit script-text"
        id="strip-edit"
        aria-label={ariaLabel}
        aria-describedby={coloured ? "confidence-legend" : undefined}
        spellCheck={false}
        dir={direction}
        data-script={scriptAttribute}
        placeholder="Type the transcription…"
        value={draft}
        disabled={disabled}
        readOnly={busy}
        aria-busy={busy || undefined}
        onFocus={(event) => markLineTextBaseline(event.currentTarget)}
        onChange={(event) => {
          if (busy) return;
          typedRef.current = event.target.value;
          onChange(event.target.value);
          syncScroll();
        }}
        onScroll={syncScroll}
        onSelect={
          onSelectionChange
            ? (event) =>
                onSelectionChange(textareaSelection(event.currentTarget))
            : undefined
        }
        aria-keyshortcuts={onSplitAtCaret ? SPLIT_ARIA_KEYSHORTCUTS : undefined}
        title={
          onSplitAtCaret
            ? `${PAGE_EDITOR_SHORTCUTS.SPLIT} splits the line at the caret`
            : undefined
        }
        onKeyDown={(event) => {
          if (busy) return;
          if (onSplitAtCaret && isSplitChord(event)) {
            event.preventDefault();
            const { selectionStart, selectionEnd, value } = event.currentTarget;
            if (caretSplitsText(value, selectionStart, selectionEnd)) {
              onSplitAtCaret(selectionStart, value);
            }
            return;
          }
          const { selectionStart, selectionEnd } = event.currentTarget;
          if (
            onJoinWithPrevious &&
            event.key === "Backspace" &&
            !event.metaKey &&
            !event.ctrlKey &&
            !event.altKey &&
            selectionStart === 0 &&
            selectionEnd === 0
          ) {
            event.preventDefault();
            onJoinWithPrevious(event.currentTarget.value);
            return;
          }
          onKeyDown(event);
        }}
      />
    </div>
  );
}
