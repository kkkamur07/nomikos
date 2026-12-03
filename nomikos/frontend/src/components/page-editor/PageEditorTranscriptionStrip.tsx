import { useEffect, useRef, useState } from "react";
import type { ChangeEventHandler, KeyboardEvent } from "react";
import type {
  InferenceModelResponse,
  LineResponse,
  TranscriptionLayerResponse,
} from "../../api/client";
import { PageEditorModelSelect } from "./PageEditorModelSelect";
import { PageEditorSegmentNav } from "./PageEditorSegmentNav";
import { StripEditBox, type StripCaretRequest } from "./StripEditBox";
import { approvedText, modelReadingFor } from "./hooks/utils";
import type { JoinSide, JoinSides } from "./lineJoin";
import { markLineTextBaseline } from "./lineTextUndo";
import { segmentsInNumberOrder } from "./segmentNumbering";
import { useStripResize } from "./hooks/useStripResize";
import { useStripTextTags } from "./hooks/useStripTextTags";
import {
  isTagShortcut,
  textareaSelection,
  TextTagBar,
} from "./PageEditorTextTags";
import { useTagsContext } from "./tagsContext";
import type { TextSpan } from "./textSpans";
import {
  transcriptionStripView,
  type StripAccept,
} from "./transcriptionStripView";

type PageEditorTranscriptionStripProps = {
  visible: boolean;
  transcriptionLayers: TranscriptionLayerResponse[];
  selectedTranscriptionLayerId: string | null;
  onSelectTranscriptionLayer: ChangeEventHandler<HTMLSelectElement>;
  selectedSegmentNumber: number | null;
  selectedSegment: LineResponse | null;
  selectedTranscriptionLayer: TranscriptionLayerResponse | null;
  approvedTextDraft: string;
  onApprovedTextDraftChange: (value: string) => void;
  /**
   * Writes the draft as Ground truth, with its inline tags when given;
   * resolves true when it was saved.
   */
  onSaveText: (textTags?: TextSpan[]) => Promise<boolean>;
  /** Copies the model's reading into Ground truth; true when it landed. */
  onApproveModelReading: () => Promise<boolean>;
  onRunSegmentOcr: () => void;
  onNavigateSegment: (direction: -1 | 1) => void;
  /** Split the open segment at the caret (Cmd/Ctrl+Shift+Enter). */
  onSplitAtCaret?: (lineId: string, offset: number, text: string) => void;
  /**
   * Backspace at the very start of the box: merge the open line into the
   * previous one in reading order. Called once the draft is saved, with what
   * each line shows (see joinSidesToSaveFirst); resolves the surviving line's
   * id, or null when nothing was merged.
   */
  onJoinWithPrevious?: (
    lineId: string,
    sides?: JoinSides,
  ) => Promise<string | null>;
  onDismiss: () => void;
  lines: LineResponse[];
  selectedSegmentId: string | null;
  transcribeModels: InferenceModelResponse[];
  selectedTranscribeModelId: string | null;
  onSelectedTranscribeModelIdChange: (modelId: string | null) => void;
  ocrRunning: boolean;
  ocrScope?: "segment" | "page" | null;
  backgroundJobsActive?: boolean;
};

type StripHeaderProps = {
  segmentNumber: number | null;
  totalSegments: number;
  ocrRunning: boolean;
  transcribeModels: InferenceModelResponse[];
  selectedTranscribeModelId: string | null;
  onSelectedTranscribeModelIdChange: (modelId: string | null) => void;
  onNavigateSegment: (direction: -1 | 1) => void;
  onDismiss: () => void;
};

function StripHeader({
  segmentNumber,
  totalSegments,
  ocrRunning,
  transcribeModels,
  selectedTranscribeModelId,
  onSelectedTranscribeModelIdChange,
  onNavigateSegment,
  onDismiss,
}: StripHeaderProps) {
  return (
    <header className="pe-strip__bar">
      <h2 className="pe-strip__heading" id="strip-heading">
        <span className="pe-strip__badge" aria-hidden="true">
          {segmentNumber ?? "-"}
        </span>
        <span id="strip-heading-text" aria-live="polite">
          {segmentNumber ? `Segment ${segmentNumber}` : "Transcription"}
        </span>
      </h2>
      <PageEditorSegmentNav
        segmentNumber={segmentNumber}
        totalSegments={totalSegments}
        onPrevious={() => onNavigateSegment(-1)}
        onNext={() => onNavigateSegment(1)}
        disabled={ocrRunning}
      />
      <PageEditorModelSelect
        label="HTR"
        ariaLabel="HTR transcription model"
        models={transcribeModels}
        selectedModelId={selectedTranscribeModelId}
        onSelectedModelIdChange={onSelectedTranscribeModelIdChange}
        disabled={ocrRunning}
      />
      <span className="pe-strip__bar-spacer" />
      <button
        type="button"
        className="pe-tb-btn"
        aria-label="Hide transcription panel"
        title="Hide panel"
        onClick={onDismiss}
      >
        ✕
      </button>
    </header>
  );
}

/** Why the segment's OCR cannot run, or undefined when it can. */
function rerunDisabledReason(
  selectedTranscribeModelId: string | null,
  selectedSegmentId: string | null,
): string | undefined {
  if (!selectedTranscribeModelId) return "Select an HTR model above";
  if (!selectedSegmentId) return "Select a segment first";
  return undefined;
}

type RerunOcrButtonProps = {
  segmentNumber: number | null;
  disabled: boolean;
  running: boolean;
  hasOutput: boolean;
  /** The chosen model's display name, or null when none is chosen. */
  modelName: string | null;
  onRun: () => void;
};

function RerunOcrButton({
  segmentNumber,
  disabled,
  running,
  hasOutput,
  modelName,
  onRun,
}: RerunOcrButtonProps) {
  const idleLabel = hasOutput ? "Re-run OCR on segment" : "Run OCR on segment";
  return (
    <button
      type="button"
      className="btn btn-outline btn-xs"
      disabled={disabled}
      aria-label={
        segmentNumber
          ? `Re-run OCR on segment ${segmentNumber}`
          : "Re-run OCR on selected segment"
      }
      title={
        modelName === null
          ? "Select an OCR model first"
          : `Run ${modelName} on this segment`
      }
      onClick={() => void onRun()}
    >
      {running ? "Running OCR…" : idleLabel}
    </button>
  );
}

function ConfidenceLegend() {
  return (
    <div
      className="pe-strip__legend"
      id="confidence-legend"
      aria-label="Confidence thresholds"
    >
      <span>
        <i className="dot dot--high" aria-hidden="true" /> high &gt;90%
      </span>
      <span>
        <i className="dot dot--mid" aria-hidden="true" /> mid 51-90%
      </span>
      <span>
        <i className="dot dot--low" aria-hidden="true" /> low ≤50%
      </span>
    </div>
  );
}

/** Runs the primary button's action; resolves true when it succeeded. */
async function runAccept(
  accept: StripAccept,
  props: PageEditorTranscriptionStripProps,
  saveText: () => Promise<boolean>,
): Promise<boolean> {
  let done: boolean;
  switch (accept.action) {
    case "approve":
      done = await props.onApproveModelReading();
      break;
    case "save":
      done = await saveText();
      break;
    case "approved":
      return false;
  }
  // Saved text has nothing typed left to undo: Cmd+Z goes to the page.
  const box = window.document.getElementById("strip-edit");
  if (done && box instanceof HTMLTextAreaElement) markLineTextBaseline(box);
  return done;
}

export function PageEditorTranscriptionStrip(
  props: PageEditorTranscriptionStripProps,
) {
  const {
    selectedSegmentNumber,
    selectedSegmentId,
    selectedTranscribeModelId,
    approvedTextDraft,
    ocrRunning,
    onRunSegmentOcr,
  } = props;
  const { height, onPointerDown, onPointerMove, onPointerUp } = useStripResize(
    240,
    props.visible,
  );
  // The Segment open now, read when an async save resolves: the render that
  // started the save holds the id from keypress time.
  const currentSegmentIdRef = useRef(selectedSegmentId);
  useEffect(() => {
    currentSegmentIdRef.current = selectedSegmentId;
  }, [selectedSegmentId]);
  const tagsEnabled = useTagsContext().enabled;
  const textTags = useStripTextTags({
    segment: props.selectedSegment,
    segmentId: selectedSegmentId,
    draft: approvedTextDraft,
    onSave: props.onSaveText,
  });
  const [caretRequest, setCaretRequest] = useState<StripCaretRequest | null>(
    null,
  );
  const joiningRef = useRef(false);
  // A join is out: the box takes no typing until it settles.
  const [joining, setJoining] = useState(false);

  if (!props.visible) {
    return null;
  }

  const view = transcriptionStripView(props);
  const output = view.modelOutputTranscription;
  const segmentOcrRunning =
    ocrRunning && props.ocrScope === "segment" && !props.backgroundJobsActive;
  const rerunReason = rerunDisabledReason(
    selectedTranscribeModelId,
    selectedSegmentId,
  );
  const rerunDisabled = rerunReason !== undefined || ocrRunning;
  const modelName = selectedTranscribeModelId
    ? (props.transcribeModels.find(
        (model) => model.id === selectedTranscribeModelId,
      )?.name ?? "HTR model")
    : null;
  const accept = view.accept;
  // Inline tags belong to the researcher's text, not to a model reading.
  const tagging =
    tagsEnabled && !view.showsModelReading && Boolean(selectedSegmentNumber);
  const acceptEnabled =
    accept !== null && !accept.disabled && Boolean(selectedSegmentNumber);

  // Cmd/Ctrl+Enter: approve or save, then move on to the next Segment. Only
  // when the saved Segment is still the open one: a researcher who moved on
  // while the save was in flight keeps the Segment (and draft) they chose.
  function onEditKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (tagging && isTagShortcut(event)) {
      event.preventDefault();
      const range = textareaSelection(event.currentTarget);
      textTags.setSelection(range);
      if (range.end > range.start) textTags.setPickerOpen(true);
      return;
    }
    if (event.key !== "Enter" || !(event.metaKey || event.ctrlKey)) return;
    // Shift is the split chord, handled by the box.
    if (event.shiftKey) return;
    event.preventDefault();
    if (!accept || !acceptEnabled) return;
    const savedSegmentId = selectedSegmentId;
    void runAccept(accept, props, textTags.save).then((done) => {
      if (done && currentSegmentIdRef.current === savedSegmentId) {
        props.onNavigateSegment(1);
      }
    });
  }

  const ordered = segmentsInNumberOrder(props.lines);
  const selectedIndex = ordered.findIndex(
    (line) => line.id === selectedSegmentId,
  );
  const previousLine = selectedIndex > 0 ? ordered[selectedIndex - 1] : null;

  // What the previous line shows, read as the strip would show it if opened.
  function previousSide(line: LineResponse): JoinSide {
    const stored = approvedText(line) ?? "";
    if (stored.trim() !== "") {
      return { groundTruth: true, text: stored, layerId: null };
    }
    const reading = modelReadingFor(line, props.selectedTranscriptionLayer);
    return {
      groundTruth: false,
      text: reading?.text ?? "",
      layerId: reading?.transcription_id ?? null,
    };
  }

  // Backspace at the start joins the open line onto the one before it. The
  // box stops taking typing at once. A typed draft is saved first so the
  // server joins it, not its older text; a model reading still on offer is
  // not approved here (useSegmentEdits saves it when the other line shows
  // Ground truth or another layer). A failed save or merge leaves the box as
  // it was.
  async function joinWithPrevious(text: string) {
    const join = props.onJoinWithPrevious;
    const lineId = selectedSegmentId;
    const segment = props.selectedSegment;
    if (!join || !lineId || !segment || !previousLine) return;
    if (joiningRef.current) return;
    // The layer of the reading the box shows untouched, read at the press.
    let layerId = view.showsModelReading
      ? (output?.transcription_id ?? null)
      : null;
    joiningRef.current = true;
    setJoining(true);
    try {
      let groundTruth = (approvedText(segment) ?? "").trim() !== "";
      if (accept?.action === "save" && !accept.disabled) {
        if (!(await runAccept(accept, props, textTags.save))) return;
        groundTruth = text.trim() !== "";
        layerId = null;
      }
      if (currentSegmentIdRef.current !== lineId) return;
      const survivorId = await join(lineId, {
        previous: previousSide(previousLine),
        current: { groundTruth, text, layerId },
      });
      if (survivorId !== null) {
        setCaretRequest({ segmentId: survivorId, tail: text.trim() });
      }
    } finally {
      joiningRef.current = false;
      setJoining(false);
    }
  }

  return (
    <section
      className="pe-strip"
      style={{ height }}
      aria-labelledby="strip-heading"
    >
      <div
        className="pe-strip__resizer"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize transcription panel"
        tabIndex={0}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      />
      <StripHeader
        segmentNumber={selectedSegmentNumber}
        totalSegments={props.lines.length}
        ocrRunning={ocrRunning}
        transcribeModels={props.transcribeModels}
        selectedTranscribeModelId={selectedTranscribeModelId}
        onSelectedTranscribeModelIdChange={
          props.onSelectedTranscribeModelIdChange
        }
        onNavigateSegment={props.onNavigateSegment}
        onDismiss={props.onDismiss}
      />

      <div className="pe-strip__content">
        <div className="pe-tx-block pe-tx-block--edit pe-tx-block--compact">
          <div className="pe-tx-block__head">
            <label className="pe-tx-block__label" htmlFor="strip-edit">
              Ground truth
            </label>
          </div>
          <StripEditBox
            segmentId={selectedSegmentId}
            draft={approvedTextDraft}
            modelReading={output}
            showsModelReading={view.showsModelReading}
            ariaLabel={view.editLabel}
            disabled={!selectedSegmentNumber}
            onChange={props.onApprovedTextDraftChange}
            onKeyDown={onEditKeyDown}
            spans={tagging ? textTags.spans : undefined}
            onSelectionChange={tagging ? textTags.setSelection : undefined}
            onSplitAtCaret={
              props.onSplitAtCaret && selectedSegmentId
                ? (offset, text) =>
                    props.onSplitAtCaret?.(selectedSegmentId, offset, text)
                : undefined
            }
            onJoinWithPrevious={
              props.onJoinWithPrevious && previousLine
                ? (text) => void joinWithPrevious(text)
                : undefined
            }
            caretRequest={caretRequest}
            busy={joining}
          />
        </div>

        <footer className="pe-strip__footer">
          <div className="pe-strip__footer-start">
            <ConfidenceLegend />
            {tagging ? (
              <TextTagBar
                spans={textTags.spans}
                selection={textTags.selection}
                pickerOpen={textTags.pickerOpen}
                onPickerOpenChange={(open) => {
                  textTags.setPickerOpen(open);
                  if (!open)
                    window.document.getElementById("strip-edit")?.focus();
                }}
                onApply={textTags.apply}
                onRemove={textTags.remove}
                openUpward
              />
            ) : null}
          </div>
          <div className="pe-strip__footer-actions">
            <RerunOcrButton
              segmentNumber={selectedSegmentNumber}
              disabled={rerunDisabled}
              running={segmentOcrRunning}
              hasOutput={Boolean(output?.text)}
              modelName={modelName}
              onRun={onRunSegmentOcr}
            />
            {accept && (
              <button
                type="button"
                className="btn btn-accent btn-xs"
                disabled={!acceptEnabled}
                aria-label={accept.label}
                title={
                  accept.disabled ? undefined : `${accept.label} (⌘/Ctrl+Enter)`
                }
                onClick={() => void runAccept(accept, props, textTags.save)}
              >
                {accept.label}
              </button>
            )}
          </div>
        </footer>
      </div>
    </section>
  );
}
