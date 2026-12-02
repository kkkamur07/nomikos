import { useLayoutEffect, useRef, useState } from "react";
import type { LineResponse } from "../../../api/client";
import {
  groundTruthSpans,
  sameSpans,
  type CodePointSelection,
} from "../PageEditorTextTags";
import {
  addSpan,
  removeSpan,
  shiftTextSpans,
  type TextSpan,
} from "../textSpans";
import { approvedText } from "./utils";

type StripTagState = {
  segmentId: string | null;
  /** The text `spans` are offsets into: the draft as last seen. */
  text: string;
  spans: TextSpan[];
};

type StripTextTagsInput = {
  segment: LineResponse | null;
  segmentId: string | null;
  draft: string;
  /** Saves the draft with these inline tags; true when it landed. */
  onSave: (textTags?: TextSpan[]) => Promise<boolean>;
};

/**
 * The strip's inline tags for the open Segment. They follow the draft as it
 * is typed (`shiftTextSpans`), snap back to the stored spans whenever the
 * draft is the stored text again and no tag edit is pending, and travel with
 * the next save. A tag edit on unchanged text saves at once; on edited text
 * it waits for the text's own save.
 */
export function useStripTextTags({
  segment,
  segmentId,
  draft,
  onSave,
}: StripTextTagsInput) {
  const storedText = segment ? (approvedText(segment) ?? "") : "";
  const stored = groundTruthSpans(segment);
  const [state, setState] = useState<StripTagState>({
    segmentId,
    text: draft,
    spans: draft === storedText ? stored : [],
  });
  const [selection, setSelection] = useState<CodePointSelection | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const versionRef = useRef(0);
  const savedVersionRef = useRef(0);
  const segmentRef = useRef(segmentId);
  const spansRef = useRef(state.spans);
  spansRef.current = state.spans;

  useLayoutEffect(() => {
    const opened = segmentRef.current !== segmentId;
    if (opened) {
      segmentRef.current = segmentId;
      savedVersionRef.current = versionRef.current;
      setSelection(null);
      setPickerOpen(false);
    }
    const dirty = versionRef.current !== savedVersionRef.current;
    setState((previous) => {
      if (!dirty && draft === storedText) {
        const same =
          previous.segmentId === segmentId &&
          previous.text === draft &&
          sameSpans(previous.spans, stored);
        return same ? previous : { segmentId, text: draft, spans: stored };
      }
      if (opened) {
        return {
          segmentId,
          text: draft,
          spans: shiftTextSpans(storedText, draft, stored),
        };
      }
      if (previous.text === draft) return previous;
      return {
        segmentId,
        text: draft,
        spans: shiftTextSpans(previous.text, draft, previous.spans),
      };
    });
  }, [segmentId, draft, storedText, stored]);

  const dirty = () => versionRef.current !== savedVersionRef.current;

  /** The tags a save sends: only when the line has or had any. */
  function payload(): TextSpan[] | undefined {
    const spans = spansRef.current;
    return spans.length > 0 || stored.length > 0 || dirty() ? spans : undefined;
  }

  async function save(): Promise<boolean> {
    const version = versionRef.current;
    const ok = await onSave(payload());
    if (ok && segmentRef.current === segmentId) {
      savedVersionRef.current = version;
    }
    return ok;
  }

  function edit(next: TextSpan[]) {
    versionRef.current += 1;
    spansRef.current = next;
    setState((previous) => ({ ...previous, spans: next }));
    // Unchanged text: the tag edit is the whole change, saved now.
    if (draft === storedText) void save();
  }

  function apply(tagId: string) {
    if (!selection || selection.end <= selection.start) return;
    edit(
      addSpan(spansRef.current, {
        tag_id: tagId,
        offset: selection.start,
        length: selection.end - selection.start,
      }),
    );
  }

  function remove(span: TextSpan) {
    edit(removeSpan(spansRef.current, span));
  }

  return {
    spans: state.segmentId === segmentId ? state.spans : stored,
    selection,
    setSelection,
    pickerOpen,
    setPickerOpen,
    apply,
    remove,
    save,
  };
}
