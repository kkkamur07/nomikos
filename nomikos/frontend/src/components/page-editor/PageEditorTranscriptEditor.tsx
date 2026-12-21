import {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { CSSProperties, JSX } from "react";

import type {
  LineResponse,
  TranscriptionLayerResponse,
} from "../../api/client";
import { ApiError } from "../../api/errors";
import {
  directionOfScript,
  dominantScript,
  rowDirection,
  textDirection,
} from "../../utils/scriptDirection";
import type {
  RowDirection,
  Script,
  TextDirection,
} from "../../utils/scriptDirection";
import { approvedText, modelTranscriptionForLine } from "./hooks/utils";
import { segmentNumbersById, segmentsInNumberOrder } from "./segmentNumbering";
import { regionSeparators, type Region } from "./regions";
import { displayText, maskStripHeight } from "./textPanelGeometry";
import type { TextSource } from "./textPanelGeometry";
import { CloseIcon } from "./EditorIcons";
import {
  groundTruthSpans,
  isTagShortcut,
  sameSpans,
  TagUnderlines,
  textareaSelection,
  TextTagBar,
  type CodePointSelection,
} from "./PageEditorTextTags";
import { useTagsContext } from "./tagsContext";
import {
  addSpan,
  removeSpan,
  shiftTextSpans,
  type TextSpan,
} from "./textSpans";
import {
  caretSplitsText,
  isSplitChord,
  SPLIT_ARIA_KEYSHORTCUTS,
} from "./pageEditorShortcuts";
import { joinCaret, type JoinSide, type JoinSides } from "./lineJoin";
import { markLineTextBaseline } from "./lineTextUndo";
import { normalizedShortcutKey } from "../../hooks/useKeyboardShortcuts";
import {
  LineReorderControls,
  lineReorderDirectionFromKey,
} from "./LineReorderControls";

const BASE_FONT_SIZE = 16;
const EMPTY_REGIONS: Region[] = [];
const REGION_SEPARATOR_STYLE: CSSProperties = {
  padding: "10px 12px 4px",
  borderTop: "1px solid var(--border, #ebe8e3)",
  fontSize: "0.75rem",
  fontWeight: 600,
  letterSpacing: "0.02em",
  color: "var(--text-3, #6b6b6b)",
};
const MIN_MASK_FONT_SIZE = 11;
const MAX_MASK_FONT_SIZE = 28;

export type PageEditorTranscriptEditorProps = {
  lines: LineResponse[];
  /**
   * The Page's regions (ADR 0011). When there are any, each region's rows
   * open with its name, and the rows in no region with "Unassigned".
   */
  regions?: Region[];
  selectedSegmentId: string | null;
  hoveredSegmentId: string | null;
  preferredLayerId?: string | null;
  fontScale?: number;
  /** Size each row by its segment's mask height relative to the page median. */
  scaleFontToMask?: boolean;
  onSelectSegment: (lineId: string) => void;
  onHoverSegment: (lineId: string | null) => void;
  onFocusSegment: (lineId: string) => void;
  /**
   * Saves a row. ``previousText`` is the Ground truth text the edit started
   * from, so the server can refuse (409) when someone else changed it since.
   * ``textTags``, when given, replaces the row's inline tags (code points of
   * ``text``); omitted, the server shifts the stored ones itself.
   */
  onCommitText: (
    lineId: string,
    text: string,
    previousText: string,
    textTags?: TextSpan[],
  ) => Promise<void>;
  /** Fetches one line again; null when it no longer exists on the server. */
  onReloadLine?: (lineId: string) => Promise<LineResponse | null>;
  /** Escape on a clean row hands focus back to its segment on the canvas. */
  onReturnToCanvas?: (lineId: string) => void;
  /**
   * Asked once when the pane mounts: true when it was opened from the
   * keyboard and the selected row should take focus.
   */
  takeFocusOnOpen?: () => boolean;
  /** Hide the side-by-side pane through the same settings path as the gear. */
  onClose: () => void;
  /**
   * Cmd/Ctrl+Shift+Enter: split a row's line at the caret, sending the row's
   * text as it stands. Resolves true once the split landed.
   */
  onSplitLine?: (
    lineId: string,
    offset: number,
    text: string,
  ) => Promise<boolean>;
  /** Bumped per line by useTranscriptDraftResets: that row starts over. */
  draftResets?: ReadonlyMap<string, number>;
  /**
   * Backspace at the very start of a row: merge its line into the previous
   * one in reading order. Called only once both rows' drafts are saved, with
   * what each row then shows (see joinSidesToSaveFirst); resolves the
   * surviving line's id, or null when nothing was merged.
   */
  onJoinWithPrevious?: (
    lineId: string,
    sides?: JoinSides,
  ) => Promise<string | null>;
  /** Transcription layers on the document, for the header layer selector. */
  transcriptionLayers?: TranscriptionLayerResponse[];
  /** Currently selected transcription layer id. */
  selectedTranscriptionLayerId?: string | null;
  /** Switches the active transcription layer from the header selector. */
  onSelectTranscriptionLayer?: (layerId: string) => void;
  /** Triggers single-line OCR on the currently selected segment. */
  onRunSegmentOcr?: () => void;
  /** True while an OCR job is running. */
  ocrRunning?: boolean;
  /** Active OCR scope ("segment" | "page" | null). */
  ocrScope?: "segment" | "page" | null;
  /** Display name of the chosen HTR model, or null when none is chosen. */
  selectedTranscribeModelName?: string | null;
  /** True when an HTR model is selected and ready for single-line OCR. */
  hasTranscribeModel?: boolean;
  /** Approves one untouched model reading into Ground truth. */
  onApproveLine?: (lineId: string, modelLayerId: string) => Promise<void>;
  /** Approves multiple untouched model readings into Ground truth at once. */
  onApproveAll?: (
    entries: readonly { lineId: string; modelLayerId: string }[],
  ) => Promise<void>;
  /**
   * Fallback script when the page has no text yet (e.g. inferred from an
   * active Syriac HTR model), so empty/new lines start with the right
   * direction and cursor side.
   */
  defaultScript?: Script | null;
  /** Moves a line one slot up or down in reading order. */
  onMoveLine?: (lineId: string, direction: "up" | "down") => void;
  /** Moves a line to an explicit 0-based reading-order index. */
  onMoveLineToIndex?: (lineId: string, targetIndex: number) => void;
  /** True while a line reorder request is in flight. */
  reorderingLines?: boolean;
};

/** What a join needs from a row: its save, and what it shows after it. */
type RowJoinHandle = {
  commit: () => Promise<boolean>;
  side: () => JoinSide;
};

type RowError = {
  kind: "conflict" | "deleted" | "session" | "other";
  message: string;
};

function rowError(error: unknown): RowError {
  if (error instanceof ApiError) {
    if (error.status === 409) {
      return { kind: "conflict", message: "Changed elsewhere." };
    }
    if (error.status === 404) {
      return {
        kind: "deleted",
        message: "This segment was deleted elsewhere. Your text is kept below.",
      };
    }
    if (error.status === 401) {
      return {
        kind: "session",
        message: "Session expired, sign in again. Your text is kept.",
      };
    }
  }
  const message = error instanceof Error ? error.message : String(error);
  return { kind: "other", message: `Not saved: ${message}` };
}

// Unsaved row drafts live in this tab's sessionStorage, keyed by line id, so a
// reload, a sign-in redirect or a page turn does not lose them. ``base`` is
// the Ground truth text the draft was typed over, sent as ``previous_text``.
const DRAFT_KEY_PREFIX = "nomikos_transcript_draft:";

type StoredDraft = { text: string; base: string };

export function readStoredDraft(lineId: string): StoredDraft | null {
  try {
    const raw = window.sessionStorage.getItem(DRAFT_KEY_PREFIX + lineId);
    if (raw === null) return null;
    const parsed = JSON.parse(raw) as Partial<StoredDraft>;
    if (typeof parsed.text !== "string" || typeof parsed.base !== "string") {
      return null;
    }
    return { text: parsed.text, base: parsed.base };
  } catch {
    return null;
  }
}

function writeStoredDraft(lineId: string, draft: StoredDraft): void {
  try {
    window.sessionStorage.setItem(
      DRAFT_KEY_PREFIX + lineId,
      JSON.stringify(draft),
    );
  } catch {
    // Storage full or blocked: the row still holds the draft in memory.
  }
}

function clearStoredDraft(lineId: string): void {
  try {
    window.sessionStorage.removeItem(DRAFT_KEY_PREFIX + lineId);
  } catch {
    // Nothing to clear when storage is blocked.
  }
}

/**
 * Rows whose line a merge or split rewrote on the server. ``discardDrafts``
 * drops their stored drafts and bumps a counter the editor keys those rows
 * on, so they mount again from the server's text.
 */
export function useTranscriptDraftResets() {
  const [draftResets, setDraftResets] = useState<ReadonlyMap<string, number>>(
    () => new Map(),
  );
  const discardDrafts = useCallback((lineIds: readonly string[]) => {
    lineIds.forEach(clearStoredDraft);
    setDraftResets((current) => {
      const next = new Map(current);
      for (const id of lineIds) next.set(id, (next.get(id) ?? 0) + 1);
      return next;
    });
  }, []);
  return { draftResets, discardDrafts };
}

/** True when any of these lines holds a draft that has not been saved. */
export function hasUnsavedTranscriptDrafts(
  lineIds: readonly string[],
): boolean {
  return lineIds.some((id) => readStoredDraft(id) !== null);
}

export const LEAVE_WITH_UNSAVED_ROWS_MESSAGE =
  "Some transcript rows are not saved. Leave this page anyway? Their text stays in this tab and comes back when you return.";

/** Asks before leaving a page whose rows hold unsaved text. */
export function confirmLeaveWithUnsavedRows(
  lineIds: readonly string[],
): boolean {
  if (!hasUnsavedTranscriptDrafts(lineIds)) return true;
  return window.confirm(LEAVE_WITH_UNSAVED_ROWS_MESSAGE);
}

/**
 * While any of these lines holds an unsaved draft, closing or reloading the
 * tab asks first, and so does following an in-app link such as Back.
 */
export function useUnsavedTranscriptGuard(lineIds: readonly string[]): void {
  const idsRef = useRef(lineIds);
  idsRef.current = lineIds;
  useEffect(() => {
    function onBeforeUnload(event: BeforeUnloadEvent) {
      if (!hasUnsavedTranscriptDrafts(idsRef.current)) return;
      event.preventDefault();
      event.returnValue = "";
    }
    function onClick(event: MouseEvent) {
      if (event.defaultPrevented || event.button !== 0) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
        return;
      }
      const anchor =
        event.target instanceof Element
          ? event.target.closest("a[href]")
          : null;
      if (!anchor || anchor.getAttribute("target") === "_blank") return;
      if (confirmLeaveWithUnsavedRows(idsRef.current)) return;
      event.preventDefault();
      event.stopPropagation();
    }
    window.addEventListener("beforeunload", onBeforeUnload);
    document.addEventListener("click", onClick, true);
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
      document.removeEventListener("click", onClick, true);
    };
  }, []);
}

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

/**
 * Row font sizes that follow the canvas: each segment's mask strip height
 * against the page median, so a tall initial line reads larger than the
 * marginal note beside it. Segments without a mask keep the base size.
 */
function maskScaledFontSizes(
  lines: LineResponse[],
  baseSize: number,
): Map<string, number> {
  const heights = new Map<string, number>();
  for (const line of lines) {
    const height = maskStripHeight(line);
    if (height !== null && height > 0) heights.set(line.id, height);
  }
  const typical = median([...heights.values()]);
  const sizes = new Map<string, number>();
  if (typical === null) return sizes;
  for (const [id, height] of heights) {
    const size = Math.round((baseSize * height) / typical);
    sizes.set(
      id,
      Math.min(MAX_MASK_FONT_SIZE, Math.max(MIN_MASK_FONT_SIZE, size)),
    );
  }
  return sizes;
}

/**
 * Scroll ``scroller`` so ``row`` rests in the middle of its visible area.
 *
 * ``scrollIntoView`` would also scroll every scrolling ancestor, which moves
 * the whole editor; setting the pane's own ``scrollTop`` moves only the pane.
 */
export function centerRowInScroller(
  row: HTMLElement,
  scroller: HTMLElement,
): void {
  const rowBox = row.getBoundingClientRect();
  const scrollerBox = scroller.getBoundingClientRect();
  const offset = rowBox.top - scrollerBox.top;
  const target =
    scroller.scrollTop + offset - (scroller.clientHeight - rowBox.height) / 2;
  const max = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
  scroller.scrollTop = Math.round(Math.min(max, Math.max(0, target)));
}

function growToContent(element: HTMLTextAreaElement): void {
  element.style.height = "auto";
  element.style.height = `${element.scrollHeight}px`;
}

type RowStatus = "dirty" | "saving" | "saved" | "unsaved";

const STATUS_LABELS: Record<RowStatus, string> = {
  dirty: "Unsaved changes",
  saving: "Saving",
  saved: "Saved",
  unsaved: "Not saved",
};

const STATUS_MARKS: Record<RowStatus, string> = {
  dirty: "●",
  saving: "…",
  saved: "✓",
  unsaved: "!",
};

function inputDirectionStyle(direction: RowDirection): CSSProperties {
  if (direction === "rtl") {
    return {
      direction: "rtl",
      unicodeBidi: "embed",
      textAlign: "right",
    };
  }
  if (direction === "ltr") {
    return {
      direction: "ltr",
      unicodeBidi: "embed",
      textAlign: "left",
    };
  }
  return {
    unicodeBidi: "plaintext",
    textAlign: "start",
  };
}

type TranscriptRowProps = {
  line: LineResponse;
  index: number;
  total: number;
  number: number;
  seedText: string;
  /** The line's stored Ground truth text ("" when none). */
  baseText: string;
  seedSource: TextSource;
  /** The model layer a model-sourced seed was read from, else null. */
  seedLayerId: string | null;
  selected: boolean;
  hovered: boolean;
  pageDirection: TextDirection;
  pageScript: Script | null;
  fontSize: number;
  prevId: string | null;
  nextId: string | null;
  onSelectSegment: (lineId: string) => void;
  onHoverSegment: (lineId: string | null) => void;
  onFocusSegment: (lineId: string) => void;
  onCommitText: (
    lineId: string,
    text: string,
    previousText: string,
    textTags?: TextSpan[],
  ) => Promise<void>;
  onApproveLine?: (lineId: string, modelLayerId: string) => Promise<void>;
  onRowApproved?: (lineId: string) => void;
  onReloadRow: (
    lineId: string,
  ) => Promise<{ seed: string; base: string; spans: TextSpan[] } | null>;
  onReturnToCanvas?: (lineId: string) => void;
  onSplitAtCaret?: (
    lineId: string,
    offset: number,
    text: string,
  ) => Promise<boolean>;
  /** Backspace at the start: join this row's line to the previous one. */
  onJoinWithPrevious?: (lineId: string) => void;
  /**
   * A join of this row is out: the text is on its way to the server, so the
   * box takes no typing until it settles (the remount would drop it).
   */
  busy: boolean;
  onFocusId: (lineId: string) => void;
  registerTextarea: (lineId: string, el: HTMLTextAreaElement | null) => void;
  registerRow: (lineId: string, el: HTMLDivElement | null) => void;
  /** The row's save and shown text, so a join can flush both rows first. */
  registerJoinHandle: (lineId: string, handle: RowJoinHandle | null) => void;
  onMoveLine?: (lineId: string, direction: "up" | "down") => void;
  onMoveLineToIndex?: (lineId: string, targetIndex: number) => void;
  reorderingLines?: boolean;
};

function TranscriptRow(props: TranscriptRowProps): JSX.Element {
  const {
    line,
    index,
    total,
    number,
    seedText,
    baseText,
    seedSource,
    seedLayerId,
    selected,
    hovered,
    pageDirection,
    pageScript,
    fontSize,
    prevId,
    nextId,
    onSelectSegment,
    onHoverSegment,
    onFocusSegment,
    onCommitText,
    onApproveLine,
    onRowApproved,
    onReloadRow,
    onReturnToCanvas,
    onSplitAtCaret,
    onJoinWithPrevious,
    busy,
    onFocusId,
    registerTextarea,
    registerRow,
    registerJoinHandle,
    onMoveLine,
    onMoveLineToIndex,
    reorderingLines = false,
  } = props;
  const [rowDragOver, setRowDragOver] = useState(false);
  const busyRef = useRef(busy);
  busyRef.current = busy;

  // A draft left unsaved by a reload or a sign-in redirect comes back here.
  const [restored] = useState(() => {
    const stored = readStoredDraft(line.id);
    if (stored === null) return null;
    if (stored.text === seedText) {
      clearStoredDraft(line.id);
      return null;
    }
    return stored;
  });
  const [draft, setDraft] = useState(restored?.text ?? seedText);
  const [edited, setEdited] = useState(restored !== null);
  const [committed, setCommitted] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<RowError | null>(null);
  // The direction a row has when it takes focus holds until it loses it, so
  // the row does not flip sides mid-word while it is typed in.
  const [focusDirection, setFocusDirection] = useState<RowDirection | null>(
    null,
  );

  const draftRef = useRef(draft);
  const committedRef = useRef(committed);
  const focusedRef = useRef(false);
  const editedRef = useRef(edited);
  editedRef.current = edited;
  const seedRef = useRef(seedText);
  const baseRef = useRef(restored?.base ?? baseText);
  const inFlightRef = useRef<Promise<boolean> | null>(null);
  const pendingRef = useRef(false);
  const errorRef = useRef(error);
  errorRef.current = error;
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  // While a split is out the row's text is already on its way to the server;
  // a save now would write the whole text back over the first piece.
  const splittingRef = useRef(false);

  // Inline tags: the stored spans, shifted locally as the text is typed and
  // sent with the next save. ``spansVersion`` counts tag edits, so a save
  // knows whether one landed while it was out.
  const tagging = useTagsContext().enabled;
  const storedSpans = groundTruthSpans(line);
  const [spans, setSpans] = useState<TextSpan[]>(storedSpans);
  const spansRef = useRef(spans);
  const storedSpansRef = useRef(storedSpans);
  const spansVersionRef = useRef(0);
  const savedSpansVersionRef = useRef(0);
  const [selection, setSelection] = useState<CodePointSelection | null>(null);
  const [tagPickerOpen, setTagPickerOpen] = useState(false);

  const replaceSpans = useCallback((next: TextSpan[]) => {
    spansRef.current = next;
    setSpans(next);
  }, []);

  const spansDirty = useCallback(
    () => spansVersionRef.current !== savedSpansVersionRef.current,
    [],
  );

  // Spans stored from outside (another save, a reload) replace the local
  // ones while the row holds no unsaved tag or text edit.
  useEffect(() => {
    if (sameSpans(storedSpans, storedSpansRef.current)) return;
    storedSpansRef.current = storedSpans;
    if (editedRef.current || spansDirty()) return;
    replaceSpans(storedSpans);
  }, [storedSpans, spansDirty, replaceSpans]);

  const effectiveSource: TextSource =
    committed !== null ? "ground_truth" : seedSource;

  // Grow to fit the content after every render that changes the draft.
  useEffect(() => {
    const element = textareaRef.current;
    if (element) growToContent(element);
  }, [draft]);

  const lineRef = useRef(line);
  const pendingExternalSyncRef = useRef(false);

  // Re-seed the draft when the saved text changes from outside, as long as
  // the row holds no unsaved draft. A focused row the user has not typed in
  // takes the new text too, or leaving it would save the old text back.
  // Also catches an immediate undo that reverted a just-committed edit before
  // React rendered the intermediate committed seedText.
  useEffect(() => {
    const lineChanged = line !== lineRef.current;
    if (lineChanged) lineRef.current = line;
    const seedChanged = seedText !== seedRef.current;
    if (seedChanged) seedRef.current = seedText;

    if (inFlightRef.current !== null) {
      if (lineChanged) pendingExternalSyncRef.current = true;
      return;
    }

    const needsPendingSync = pendingExternalSyncRef.current;
    pendingExternalSyncRef.current = false;

    if (!seedChanged && !lineChanged && !needsPendingSync) {
      // The same text now stored as Ground truth (a join saved a model
      // reading): a later edit starts from that.
      if (!editedRef.current) baseRef.current = baseText;
      return;
    }
    if (editedRef.current) return;
    const lostGroundTruth =
      seedSource !== "ground_truth" && committedRef.current !== null;
    if (
      !seedChanged &&
      !lostGroundTruth &&
      draftRef.current === seedText &&
      baseRef.current === baseText
    ) {
      return;
    }
    baseRef.current = baseText;
    draftRef.current = seedText;
    textUndoRef.current = [];
    textRedoRef.current = [];
    setDraft(seedText);
    markLineTextBaseline(textareaRef.current, seedText);
    if (!spansDirty()) replaceSpans(storedSpansRef.current);
    // Our own save coming back as the page's text keeps its "Saved" mark,
    // unless Ground truth was cleared (e.g. undoing an Approve back to model).
    if (seedSource !== "ground_truth" || seedText !== committedRef.current) {
      committedRef.current = null;
      setCommitted(null);
    }
    setEdited(false);
    setError(null);
  }, [line, seedText, baseText, seedSource, saving, spansDirty, replaceSpans]);

  const saveLoop = useCallback(async (): Promise<boolean> => {
    setSaving(true);
    setError(null);
    let failed = false;
    do {
      pendingRef.current = false;
      const sent = draftRef.current;
      const spansVersion = spansVersionRef.current;
      if (
        sent === (committedRef.current ?? seedRef.current) &&
        spansVersion === savedSpansVersionRef.current
      ) {
        break;
      }
      const trimmed = sent.trim();
      const sentSpans = shiftTextSpans(sent, trimmed, spansRef.current);
      // Tags go with the text whenever the row has or had any, so the server
      // stores exactly the spans shown here.
      const withTags =
        spansVersion !== savedSpansVersionRef.current ||
        sentSpans.length > 0 ||
        storedSpansRef.current.length > 0;
      try {
        if (withTags) {
          await onCommitText(line.id, trimmed, baseRef.current, sentSpans);
        } else {
          await onCommitText(line.id, trimmed, baseRef.current);
        }
      } catch (unknownError) {
        setError(rowError(unknownError));
        failed = true;
        break;
      }
      savedSpansVersionRef.current = spansVersion;
      if (
        draftRef.current === sent &&
        spansVersionRef.current === spansVersion
      ) {
        replaceSpans(sentSpans);
      }
      baseRef.current = trimmed;
      committedRef.current = trimmed;
      setCommitted(trimmed);
      // Text typed while the save was out stays in the row, still unsaved.
      if (draftRef.current === sent) {
        draftRef.current = trimmed;
        textUndoRef.current = [];
        textRedoRef.current = [];
        setDraft(trimmed);
        // Saved text has nothing typed left to undo: Cmd+Z goes to the page.
        markLineTextBaseline(textareaRef.current, trimmed);
        setEdited(false);
        clearStoredDraft(line.id);
      } else {
        writeStoredDraft(line.id, {
          text: draftRef.current,
          base: baseRef.current,
        });
      }
    } while (pendingRef.current);
    setSaving(false);
    inFlightRef.current = null;
    return (
      !failed &&
      draftRef.current === (committedRef.current ?? seedRef.current) &&
      !spansDirty()
    );
  }, [line.id, onCommitText, spansDirty, replaceSpans]);

  // A commit asked for while a save is out is queued: it runs once with the
  // latest draft when that save returns, and only then reports its result.
  const commitNow = useCallback((): Promise<boolean> => {
    if (splittingRef.current) return Promise.resolve(false);
    // Sending the same text again cannot succeed while the server holds
    // other text or no line at all; only "Reload row" moves such a row on.
    const blocked = errorRef.current?.kind;
    if (blocked === "conflict" || blocked === "deleted") {
      return Promise.resolve(false);
    }
    if (inFlightRef.current !== null) {
      pendingRef.current = true;
      return inFlightRef.current;
    }
    const seed = committedRef.current ?? seedRef.current;
    if (draftRef.current === seed && !spansDirty()) {
      return Promise.resolve(true);
    }
    const run = saveLoop();
    inFlightRef.current = run;
    return run;
  }, [saveLoop, spansDirty]);

  const seedLayerIdRef = useRef(seedLayerId);
  seedLayerIdRef.current = seedLayerId;
  // Explicit per-row text undo/redo stack so Cmd/Ctrl+Z stays 100% reliable
  // even across controlled React updates, RTL dir flips (e.g. mixed Latin +
  // Syriac), and re-renders where browsers wipe native textarea history.
  const textUndoRef = useRef<string[]>([]);
  const textRedoRef = useRef<string[]>([]);

  const applyRowDraft = useCallback(
    (nextValue: string) => {
      if (spansRef.current.length > 0) {
        replaceSpans(
          shiftTextSpans(draftRef.current, nextValue, spansRef.current),
        );
      }
      draftRef.current = nextValue;
      setDraft(nextValue);
      setEdited(nextValue !== (committedRef.current ?? seedRef.current));
      setError(null);
      if (nextValue === (committedRef.current ?? seedRef.current)) {
        clearStoredDraft(line.id);
      } else {
        writeStoredDraft(line.id, { text: nextValue, base: baseRef.current });
      }
    },
    [line.id, replaceSpans],
  );

  const canApprove =
    effectiveSource === "model" && !edited && draft.trim() !== "";

  /**
   * Approves an untouched model reading as Ground truth without requiring a
   * dummy edit. Uses ``onApproveLine`` (copy-to-ground-truth) when wired, or
   * falls back to ``onCommitText``.
   */
  const approveRow = useCallback(async (): Promise<boolean> => {
    if (splittingRef.current || busyRef.current) return false;
    if (inFlightRef.current !== null) return inFlightRef.current;
    const trimmed = draftRef.current.trim();
    if (trimmed === "") return false;
    const run = (async (): Promise<boolean> => {
      setSaving(true);
      setError(null);
      try {
        if (onApproveLine && seedLayerIdRef.current !== null) {
          await onApproveLine(line.id, seedLayerIdRef.current);
        } else {
          await onCommitText(line.id, trimmed, baseRef.current);
        }
      } catch (unknownError) {
        setError(rowError(unknownError));
        return false;
      } finally {
        setSaving(false);
        inFlightRef.current = null;
      }
      baseRef.current = trimmed;
      committedRef.current = trimmed;
      setCommitted(trimmed);
      draftRef.current = trimmed;
      textUndoRef.current = [];
      textRedoRef.current = [];
      setDraft(trimmed);
      markLineTextBaseline(textareaRef.current, trimmed);
      setEdited(false);
      clearStoredDraft(line.id);
      onRowApproved?.(line.id);
      return true;
    })();
    inFlightRef.current = run;
    return run;
  }, [line.id, onApproveLine, onCommitText, onRowApproved]);

  useEffect(() => {
    registerJoinHandle(line.id, {
      commit: commitNow,
      side: () => {
        const groundTruth = baseRef.current.trim() !== "";
        // Only an untouched model reading belongs to a layer; anything
        // typed was saved by the join's commit and is Ground truth.
        const showsSeed = draftRef.current === seedRef.current;
        return {
          groundTruth,
          text: draftRef.current,
          layerId: groundTruth || !showsSeed ? null : seedLayerIdRef.current,
        };
      },
    });
    return () => registerJoinHandle(line.id, null);
  }, [line.id, commitNow, registerJoinHandle]);

  /** A tag edit saves at once, with the text the row holds now. */
  function editSpans(next: TextSpan[]) {
    spansVersionRef.current += 1;
    replaceSpans(next);
    void commitNow();
  }

  function applyTag(tagId: string) {
    const range = selection;
    const element = textareaRef.current;
    if (range && range.end > range.start) {
      editSpans(
        addSpan(spansRef.current, {
          tag_id: tagId,
          offset: range.start,
          length: range.end - range.start,
        }),
      );
    }
    element?.focus({ preventScroll: true });
  }

  async function reloadRow(): Promise<void> {
    const fresh = await onReloadRow(line.id);
    if (fresh === null) {
      setError(rowError(new ApiError("Not found", 404)));
      return;
    }
    seedRef.current = fresh.seed;
    baseRef.current = fresh.base;
    draftRef.current = fresh.seed;
    textUndoRef.current = [];
    textRedoRef.current = [];
    setDraft(fresh.seed);
    markLineTextBaseline(textareaRef.current, fresh.seed);
    storedSpansRef.current = fresh.spans;
    savedSpansVersionRef.current = spansVersionRef.current;
    replaceSpans(fresh.spans);
    committedRef.current = null;
    setCommitted(null);
    setEdited(false);
    setError(null);
    clearStoredDraft(line.id);
  }

  // RTL script letters in the row enforce RTL immediately (even while focused,
  // so typing Syriac into an empty or LTR-focused row flips to RTL right
  // away). Otherwise hold the focus direction until blur so typing digits,
  // punctuation or brief Latin glosses on an RTL page does not jump mid-edit;
  // empty rows take the page's direction (or the active model's script) so the
  // caret starts on the right side for Syriac/RTL.
  const textScript = dominantScript(draft);
  const direction: RowDirection =
    textScript !== null && directionOfScript(textScript) === "rtl"
      ? "rtl"
      : (focusDirection ?? rowDirection(draft, pageDirection));
  const script = textScript ?? pageScript;
  const directionStyle = inputDirectionStyle(direction);
  const status =
    error !== null
      ? "unsaved"
      : saving
        ? "saving"
        : edited
          ? "dirty"
          : committed !== null
            ? "saved"
            : null;

  const classNames = ["pe-transcript-row"];
  if (selected) classNames.push("is-selected");
  if (hovered) classNames.push("is-hovered");
  if (effectiveSource === "model" && !edited) classNames.push("is-model");
  if (saving) classNames.push("is-saving");
  if (error !== null) classNames.push("has-error");
  if (edited) classNames.push("is-dirty");
  if (rowDragOver) classNames.push("is-drag-over");

  const canReorder = Boolean(onMoveLine);

  return (
    <div
      ref={(element) => registerRow(line.id, element)}
      className={classNames.join(" ")}
      role="listitem"
      data-line-id={line.id}
      data-status={status ?? undefined}
      style={{ fontSize: `${fontSize}px` }}
      onMouseEnter={() => onHoverSegment(line.id)}
      onMouseLeave={() => onHoverSegment(null)}
      onDragOver={
        canReorder
          ? (event) => {
              if (busy || reorderingLines) return;
              event.preventDefault();
              if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
              setRowDragOver(true);
            }
          : undefined
      }
      onDragLeave={canReorder ? () => setRowDragOver(false) : undefined}
      onDrop={
        canReorder
          ? (event) => {
              setRowDragOver(false);
              if (busy || reorderingLines) return;
              if (
                event.target instanceof Element &&
                event.target.closest(".pe-line-reorder")
              ) {
                return;
              }
              event.preventDefault();
              const sourceLineId = event.dataTransfer?.getData("text/plain");
              if (!sourceLineId || sourceLineId === line.id) return;
              onMoveLineToIndex?.(sourceLineId, index);
            }
          : undefined
      }
    >
      <span className="pe-transcript-num">{number}</span>
      <div className="pe-transcript-field">
        <textarea
          ref={(element) => {
            textareaRef.current = element;
            registerTextarea(line.id, element);
          }}
          className="pe-transcript-input"
          rows={1}
          spellCheck={false}
          dir={direction}
          data-script={script ?? undefined}
          style={directionStyle}
          aria-label={`Segment ${number} text`}
          aria-keyshortcuts={
            onSplitAtCaret ? SPLIT_ARIA_KEYSHORTCUTS : undefined
          }
          value={draft}
          readOnly={busy}
          aria-busy={busy || undefined}
          onChange={(event) => {
            if (busyRef.current) return;
            const value = event.target.value;
            if (value !== draftRef.current) {
              const stack = textUndoRef.current;
              if (stack[stack.length - 1] !== draftRef.current) {
                stack.push(draftRef.current);
                if (stack.length > 100) stack.shift();
              }
              textRedoRef.current = [];
            }
            applyRowDraft(value);
          }}
          onSelect={(event) =>
            setSelection(textareaSelection(event.currentTarget))
          }
          onFocus={(event) => {
            focusedRef.current = true;
            markLineTextBaseline(event.currentTarget);
            setFocusDirection(rowDirection(draftRef.current, pageDirection));
            onSelectSegment(line.id);
            onFocusSegment(line.id);
          }}
          onBlur={() => {
            focusedRef.current = false;
            setFocusDirection(null);
            void commitNow();
          }}
          onKeyDown={(event) => {
            // A join is out: no save, split, revert or second join meanwhile.
            if (busy) return;
            const mod = (event.ctrlKey || event.metaKey) && !event.altKey;
            const shortcutKey = normalizedShortcutKey(event.nativeEvent);
            const isZ = shortcutKey === "z";
            const isY = shortcutKey === "y";
            if (mod && !event.shiftKey && isZ) {
              const prev = textUndoRef.current.pop();
              if (prev !== undefined) {
                event.preventDefault();
                event.stopPropagation();
                textRedoRef.current.push(draftRef.current);
                applyRowDraft(prev);
                return;
              }
              // Nothing left in this row's text undo stack: mark baseline so
              // the window shortcut handler can undo the latest canvas edit.
              markLineTextBaseline(event.currentTarget, draftRef.current);
              return;
            }
            if (mod && ((event.shiftKey && isZ) || (!event.shiftKey && isY))) {
              const next = textRedoRef.current.pop();
              if (next !== undefined) {
                event.preventDefault();
                event.stopPropagation();
                textUndoRef.current.push(draftRef.current);
                applyRowDraft(next);
                return;
              }
              markLineTextBaseline(event.currentTarget, draftRef.current);
              return;
            }
            const reorderDirection = onMoveLine
              ? lineReorderDirectionFromKey(event)
              : null;
            if (reorderDirection !== null) {
              event.preventDefault();
              if (reorderingLines) return;
              if (reorderDirection === "up" && index > 0) {
                onMoveLine?.(line.id, "up");
              } else if (reorderDirection === "down" && index < total - 1) {
                onMoveLine?.(line.id, "down");
              }
              return;
            }
            if (tagging && isTagShortcut(event)) {
              event.preventDefault();
              const range = textareaSelection(event.currentTarget);
              setSelection(range);
              if (range.end > range.start) setTagPickerOpen(true);
            } else if (isSplitChord(event)) {
              event.preventDefault();
              const { selectionStart, selectionEnd } = event.currentTarget;
              const text = draftRef.current;
              if (
                !onSplitAtCaret ||
                splittingRef.current ||
                !caretSplitsText(text, selectionStart, selectionEnd)
              ) {
                return;
              }
              splittingRef.current = true;
              void onSplitAtCaret(line.id, selectionStart, text).finally(() => {
                splittingRef.current = false;
              });
            } else if (
              event.key === "Enter" &&
              (event.ctrlKey || event.metaKey)
            ) {
              event.preventDefault();
              if (canApprove) {
                void approveRow().then((ok) => {
                  if (ok && nextId !== null) onFocusId(nextId);
                });
              } else {
                void commitNow();
              }
            } else if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              const action = canApprove ? approveRow() : commitNow();
              void action.then((ok) => {
                if (ok && nextId !== null) onFocusId(nextId);
              });
            } else if (event.key === "Escape") {
              const seed = committedRef.current ?? seedRef.current;
              if (draftRef.current === seed && error === null) {
                onReturnToCanvas?.(line.id);
                return;
              }
              draftRef.current = seed;
              textUndoRef.current = [];
              textRedoRef.current = [];
              setDraft(seed);
              markLineTextBaseline(event.currentTarget, seed);
              setEdited(false);
              setError(null);
              clearStoredDraft(line.id);
              if (!spansDirty()) replaceSpans(storedSpansRef.current);
            } else if (event.key === "ArrowDown") {
              event.preventDefault();
              if (nextId !== null) onFocusId(nextId);
            } else if (event.key === "ArrowUp") {
              event.preventDefault();
              if (prevId !== null) onFocusId(prevId);
            } else if (event.key === "Tab") {
              // Past the first or last row Tab leaves the list as usual.
              const targetId = event.shiftKey ? prevId : nextId;
              if (targetId !== null) {
                event.preventDefault();
                onFocusId(targetId);
              }
            }
          }}
        />
        {spans.length > 0 ? (
          <div
            className="pe-transcript-input pe-tag-mirror"
            aria-hidden="true"
            dir={direction}
            data-script={script ?? undefined}
            style={directionStyle}
          >
            <TagUnderlines text={draft} spans={spans} />{" "}
          </div>
        ) : null}
      </div>
      <div className="pe-transcript-row-actions">
        {onMoveLine ? (
          <LineReorderControls
            lineId={line.id}
            index={index}
            total={total}
            lineNumber={number}
            disabled={busy || reorderingLines}
            onMove={onMoveLine}
            onMoveToIndex={onMoveLineToIndex}
          />
        ) : null}
        {canApprove && !saving ? (
          <button
            type="button"
            className="pe-transcript-approve"
            aria-label={`Approve segment ${number}`}
            title="Approve model reading (Enter)"
            disabled={busy}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => void approveRow()}
          >
            Approve
          </button>
        ) : (
          <span
            className="pe-transcript-status"
            aria-label={status === null ? undefined : STATUS_LABELS[status]}
            title={status === null ? undefined : STATUS_LABELS[status]}
          >
            {status === null ? "" : STATUS_MARKS[status]}
          </span>
        )}
      </div>
      {tagging && selected ? (
        <TextTagBar
          spans={spans}
          selection={selection}
          pickerOpen={tagPickerOpen}
          onPickerOpenChange={(open) => {
            setTagPickerOpen(open);
            if (!open) textareaRef.current?.focus({ preventScroll: true });
          }}
          onApply={applyTag}
          onRemove={(span) => editSpans(removeSpan(spansRef.current, span))}
        />
      ) : null}
      {error !== null ? (
        <p className="pe-transcript-error" role="alert">
          {error.message}
          {error.kind === "conflict" ? (
            <>
              {" "}
              <button
                type="button"
                className="pe-transcript-reload"
                onClick={() => void reloadRow()}
              >
                Reload row
              </button>
            </>
          ) : null}
        </p>
      ) : null}
    </div>
  );
}

export function PageEditorTranscriptEditor(
  props: PageEditorTranscriptEditorProps,
): JSX.Element {
  const {
    lines,
    regions = EMPTY_REGIONS,
    selectedSegmentId,
    hoveredSegmentId,
    preferredLayerId = null,
    fontScale = 1,
    scaleFontToMask = false,
    onSelectSegment,
    onHoverSegment,
    onFocusSegment,
    onCommitText,
    onReloadLine,
    onReturnToCanvas,
    takeFocusOnOpen,
    onClose,
    onSplitLine,
    draftResets,
    onJoinWithPrevious,
    transcriptionLayers,
    selectedTranscriptionLayerId = null,
    onSelectTranscriptionLayer,
    onRunSegmentOcr,
    ocrRunning = false,
    ocrScope = null,
    selectedTranscribeModelName = null,
    hasTranscribeModel = false,
    onApproveLine,
    onApproveAll,
    defaultScript = null,
    onMoveLine,
    onMoveLineToIndex,
    reorderingLines = false,
  } = props;

  // Rows follow the stored Segment order, the same sequence the canvas numbers.
  const ordered = useMemo(() => segmentsInNumberOrder(lines), [lines]);
  const numbers = useMemo(() => segmentNumbersById(lines), [lines]);
  const separators = useMemo(
    () => regionSeparators(ordered, regions),
    [ordered, regions],
  );
  const seeds = useMemo(
    () =>
      new Map(
        lines.map((line) => [line.id, displayText(line, preferredLayerId)]),
      ),
    [lines, preferredLayerId],
  );
  const pageScript = useMemo(
    () =>
      dominantScript([...seeds.values()].map((seed) => seed.text)) ??
      defaultScript ??
      null,
    [seeds, defaultScript],
  );
  const pageDirection = useMemo(
    () =>
      textDirection(
        [...seeds.values()].map((seed) => seed.text),
        defaultScript ? directionOfScript(defaultScript) : "ltr",
      ),
    [seeds, defaultScript],
  );

  // Track rows approved locally so "Approve all" stays in sync even before a
  // parent reload replaces `lines`.
  const [locallyApprovedIds, setLocallyApprovedIds] = useState<
    ReadonlySet<string>
  >(() => new Set());
  useEffect(() => {
    setLocallyApprovedIds(new Set());
  }, [lines, preferredLayerId]);

  const markRowApproved = useCallback((lineId: string) => {
    setLocallyApprovedIds((current) => {
      if (current.has(lineId)) return current;
      const next = new Set(current);
      next.add(lineId);
      return next;
    });
  }, []);

  const unapprovedModelEntries = useMemo(() => {
    const entries: {
      lineId: string;
      modelLayerId: string | null;
      text: string;
      baseText: string;
    }[] = [];
    for (const line of ordered) {
      if (locallyApprovedIds.has(line.id)) continue;
      const seed = seeds.get(line.id);
      if (!seed || seed.source !== "model" || seed.text.trim() === "") continue;
      const modelTx = modelTranscriptionForLine(line, preferredLayerId);
      entries.push({
        lineId: line.id,
        modelLayerId: modelTx?.transcription_id ?? null,
        text: seed.text,
        baseText: approvedText(line) ?? "",
      });
    }
    return entries;
  }, [ordered, locallyApprovedIds, seeds, preferredLayerId]);

  const [approvingAll, setApprovingAll] = useState(false);
  const [approveAllError, setApproveAllError] = useState<string | null>(null);

  const handleApproveAll = useCallback(async () => {
    if (approvingAll || unapprovedModelEntries.length === 0) return;
    setApprovingAll(true);
    setApproveAllError(null);
    try {
      const layerEntries = unapprovedModelEntries.filter(
        (entry): entry is typeof entry & { modelLayerId: string } =>
          entry.modelLayerId !== null,
      );
      if (
        onApproveAll &&
        layerEntries.length === unapprovedModelEntries.length
      ) {
        await onApproveAll(
          layerEntries.map(({ lineId, modelLayerId }) => ({
            lineId,
            modelLayerId,
          })),
        );
      } else if (
        onApproveLine &&
        layerEntries.length === unapprovedModelEntries.length
      ) {
        for (const { lineId, modelLayerId } of layerEntries) {
          await onApproveLine(lineId, modelLayerId);
        }
      } else {
        for (const entry of unapprovedModelEntries) {
          await onCommitText(entry.lineId, entry.text.trim(), entry.baseText);
        }
      }
      setLocallyApprovedIds((current) => {
        const next = new Set(current);
        for (const entry of unapprovedModelEntries) next.add(entry.lineId);
        return next;
      });
    } catch (unknownError) {
      setApproveAllError(rowError(unknownError).message);
    } finally {
      setApprovingAll(false);
    }
  }, [
    approvingAll,
    unapprovedModelEntries,
    onApproveAll,
    onApproveLine,
    onCommitText,
  ]);

  const selectedSegmentNumber =
    selectedSegmentId !== null
      ? (numbers.get(selectedSegmentId) ?? null)
      : null;
  const segmentOcrRunning = ocrRunning && ocrScope === "segment";
  const segmentOcrDisabled =
    !selectedSegmentId || !hasTranscribeModel || ocrRunning;
  const baseFontSize = BASE_FONT_SIZE * fontScale;
  const maskFontSizes = useMemo(
    () =>
      scaleFontToMask
        ? maskScaledFontSizes(lines, baseFontSize)
        : new Map<string, number>(),
    [lines, scaleFontToMask, baseFontSize],
  );

  const textareaEls = useRef(new Map<string, HTMLTextAreaElement>());
  const rowEls = useRef(new Map<string, HTMLDivElement>());
  const rowJoinHandles = useRef(new Map<string, RowJoinHandle>());
  // The two rows of a join that is out, and the guard against a second one.
  const [joiningIds, setJoiningIds] = useState<readonly string[]>([]);
  const joiningRef = useRef(false);
  const scrollerRef = useRef<HTMLDivElement>(null);

  const centerRow = useCallback((id: string): void => {
    const row = rowEls.current.get(id);
    const scroller = scrollerRef.current;
    if (row && scroller) centerRowInScroller(row, scroller);
  }, []);

  // Arrow keys, Enter and Tab move between rows here. The browser's own
  // focus scroll would leave the new row at an edge, so it is suppressed and
  // the row is centred like a selection from the canvas.
  const focusId = useCallback(
    (id: string): void => {
      textareaEls.current.get(id)?.focus({ preventScroll: true });
      centerRow(id);
    },
    [centerRow],
  );

  // After a split the first piece's row mounts again (its draft was reset);
  // focus follows it there once the new textarea is in place. After a join
  // the caret goes where the joined line's text begins: just before
  // ``tail``, the text the later row held.
  const pendingFocusRef = useRef<{
    id: string;
    stale: HTMLTextAreaElement | undefined;
    tail?: string;
  } | null>(null);
  const focusPending = useCallback(() => {
    const pending = pendingFocusRef.current;
    if (!pending) return;
    const element = textareaEls.current.get(pending.id);
    if (!element || element === pending.stale) return;
    pendingFocusRef.current = null;
    element.focus({ preventScroll: true });
    if (pending.tail !== undefined) {
      const caret = joinCaret(element.value, pending.tail);
      element.setSelectionRange(caret, caret);
    }
  }, []);
  useEffect(focusPending);
  const splitAtCaret = useMemo(() => {
    if (!onSplitLine) return undefined;
    return async (id: string, offset: number, text: string) => {
      const stale = textareaEls.current.get(id);
      const ok = await onSplitLine(id, offset, text);
      if (ok) {
        pendingFocusRef.current = { id, stale };
        focusPending();
      }
      return ok;
    };
  }, [onSplitLine, focusPending]);

  // Backspace at the start of a row joins it onto the row before. Both rows
  // stop taking typing at once; both drafts are saved before the merge is
  // asked for, so the merge joins what is on screen. A failed save or merge
  // leaves both rows as they were, editable again.
  const joinWithPrevious = useMemo(() => {
    if (!onJoinWithPrevious) return undefined;
    return async (id: string) => {
      if (joiningRef.current) return;
      const index = ordered.findIndex((line) => line.id === id);
      const previousId = index > 0 ? ordered[index - 1].id : null;
      const current = rowJoinHandles.current.get(id);
      const previous =
        previousId === null
          ? undefined
          : rowJoinHandles.current.get(previousId);
      if (previousId === null || !current || !previous) return;
      joiningRef.current = true;
      setJoiningIds([previousId, id]);
      try {
        if (!(await current.commit()) || !(await previous.commit())) return;
        const sides = { previous: previous.side(), current: current.side() };
        const stale = new Map(textareaEls.current);
        const survivorId = await onJoinWithPrevious(id, sides);
        if (survivorId === null) return;
        pendingFocusRef.current = {
          id: survivorId,
          stale: stale.get(survivorId),
          tail: sides.current.text.trim(),
        };
        focusPending();
      } finally {
        joiningRef.current = false;
        setJoiningIds([]);
      }
    };
  }, [onJoinWithPrevious, ordered, focusPending]);

  const registerJoinHandle = useCallback(
    (id: string, handle: RowJoinHandle | null): void => {
      if (handle) rowJoinHandles.current.set(id, handle);
      else rowJoinHandles.current.delete(id);
    },
    [],
  );

  // A reloaded row reads its text the same way the seeds above do.
  const reloadRow = useCallback(
    async (
      id: string,
    ): Promise<{ seed: string; base: string; spans: TextSpan[] } | null> => {
      if (!onReloadLine) return null;
      const fresh = await onReloadLine(id);
      if (fresh === null) return null;
      return {
        seed: displayText(fresh, preferredLayerId).text,
        base: approvedText(fresh) ?? "",
        spans: groundTruthSpans(fresh),
      };
    },
    [onReloadLine, preferredLayerId],
  );

  // Opened from the keyboard (T), the pane takes focus on the selected row.
  const takeFocusOnOpenRef = useRef(takeFocusOnOpen);
  const selectedOnOpenRef = useRef(selectedSegmentId);
  useEffect(() => {
    const id = selectedOnOpenRef.current;
    if (id === null || !takeFocusOnOpenRef.current?.()) return;
    textareaEls.current.get(id)?.focus({ preventScroll: true });
    const row = rowEls.current.get(id);
    const scroller = scrollerRef.current;
    if (row && scroller) centerRowInScroller(row, scroller);
  }, []);

  const registerTextarea = useCallback(
    (id: string, element: HTMLTextAreaElement | null): void => {
      if (element) textareaEls.current.set(id, element);
      else textareaEls.current.delete(id);
    },
    [],
  );

  const registerRow = useCallback(
    (id: string, element: HTMLDivElement | null): void => {
      if (element) rowEls.current.set(id, element);
      else rowEls.current.delete(id);
    },
    [],
  );

  // Centre an incoming selection (canvas click, canvas keyboard navigation)
  // without moving keyboard focus. A row that already holds focus was picked
  // here, by a click that must not slide it out from under the pointer or by
  // a key that ``focusId`` has already centred.
  useEffect(() => {
    if (selectedSegmentId === null) return;
    const row = rowEls.current.get(selectedSegmentId);
    if (!row) return;
    if (row.contains(document.activeElement)) return;
    centerRow(selectedSegmentId);
  }, [selectedSegmentId, centerRow]);

  return (
    <div
      className="pe-transcript-wrap"
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        minHeight: 0,
      }}
    >
      <div className="pe-transcript-header">
        <span className="pe-transcript-title">Transcript</span>
        <div className="pe-transcript-header-controls">
          {transcriptionLayers &&
          transcriptionLayers.length > 0 &&
          onSelectTranscriptionLayer ? (
            <select
              className="pe-transcript-layer-select"
              aria-label="Transcription layer"
              title="Transcription layer"
              value={selectedTranscriptionLayerId ?? ""}
              disabled={ocrRunning}
              onChange={(event) =>
                onSelectTranscriptionLayer(event.target.value)
              }
            >
              {transcriptionLayers.map((layer) => (
                <option key={layer.id} value={layer.id}>
                  {layer.name}
                </option>
              ))}
            </select>
          ) : null}
          {unapprovedModelEntries.length > 0 ? (
            <button
              type="button"
              className="pe-transcript-header-btn pe-transcript-approve-all"
              disabled={approvingAll}
              aria-label={`Approve all ${unapprovedModelEntries.length} model readings`}
              title="Approve all unapproved model readings as Ground truth"
              onClick={() => void handleApproveAll()}
            >
              {approvingAll
                ? "Approving…"
                : `Approve all (${unapprovedModelEntries.length})`}
            </button>
          ) : null}
          {onRunSegmentOcr ? (
            <button
              type="button"
              className="pe-transcript-header-btn"
              disabled={segmentOcrDisabled}
              aria-label={
                selectedSegmentNumber
                  ? `Re-run OCR on segment ${selectedSegmentNumber}`
                  : "Re-run OCR on selected segment"
              }
              title={
                !hasTranscribeModel
                  ? "Select an HTR model first"
                  : !selectedSegmentId
                    ? "Select a segment first"
                    : selectedTranscribeModelName
                      ? `Run ${selectedTranscribeModelName} on segment ${selectedSegmentNumber ?? ""}`.trim()
                      : "Run OCR on selected segment"
              }
              onClick={onRunSegmentOcr}
            >
              {segmentOcrRunning ? "Running OCR…" : "Run OCR"}
            </button>
          ) : null}
          <button
            type="button"
            className="pe-icon-btn"
            title="Hide transcript pane"
            aria-label="Hide transcript pane"
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>
      </div>
      {approveAllError !== null ? (
        <p className="pe-transcript-header-error" role="alert">
          {approveAllError}
        </p>
      ) : null}
      <div
        ref={scrollerRef}
        className="pe-transcript"
        role="list"
        style={{ flex: 1, minHeight: 0, height: "auto" }}
      >
        {ordered.length === 0 ? (
          <p
            className="pe-transcript-empty"
            role="note"
            style={{
              color: "var(--text-3, #6b6b6b)",
              padding: "24px 16px",
              textAlign: "center",
              fontSize: "0.9rem",
              lineHeight: 1.5,
              margin: 0,
            }}
          >
            No segments yet. Run segmentation and transcription from the
            Workflow menu, and the lines appear here.
          </p>
        ) : null}
        {ordered.map((line, index) => (
          <Fragment key={line.id}>
            {separators.has(line.id) ? (
              <div
                className="pe-transcript-region"
                role="heading"
                aria-level={3}
                style={REGION_SEPARATOR_STYLE}
              >
                {separators.get(line.id)}
              </div>
            ) : null}
            <TranscriptRow
              key={draftResets?.get(line.id) ?? 0}
              line={line}
              index={index}
              total={ordered.length}
              number={numbers.get(line.id) ?? index + 1}
              seedText={seeds.get(line.id)?.text ?? ""}
              baseText={approvedText(line) ?? ""}
              seedSource={seeds.get(line.id)?.source ?? "none"}
              seedLayerId={
                seeds.get(line.id)?.source === "model"
                  ? (modelTranscriptionForLine(line, preferredLayerId)
                      ?.transcription_id ?? null)
                  : null
              }
              selected={line.id === selectedSegmentId}
              hovered={line.id === hoveredSegmentId}
              pageDirection={pageDirection}
              pageScript={pageScript}
              fontSize={maskFontSizes.get(line.id) ?? baseFontSize}
              prevId={ordered[index - 1]?.id ?? null}
              nextId={ordered[index + 1]?.id ?? null}
              onSelectSegment={onSelectSegment}
              onHoverSegment={onHoverSegment}
              onFocusSegment={onFocusSegment}
              onCommitText={onCommitText}
              onApproveLine={onApproveLine}
              onRowApproved={markRowApproved}
              onReloadRow={reloadRow}
              onReturnToCanvas={onReturnToCanvas}
              onSplitAtCaret={splitAtCaret}
              onJoinWithPrevious={
                joinWithPrevious ? (id) => void joinWithPrevious(id) : undefined
              }
              busy={joiningIds.includes(line.id)}
              onFocusId={focusId}
              registerTextarea={registerTextarea}
              registerRow={registerRow}
              registerJoinHandle={registerJoinHandle}
              onMoveLine={onMoveLine}
              onMoveLineToIndex={onMoveLineToIndex}
              reorderingLines={reorderingLines}
            />
          </Fragment>
        ))}
      </div>
    </div>
  );
}
