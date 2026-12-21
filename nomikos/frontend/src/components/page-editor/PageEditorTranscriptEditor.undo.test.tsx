/**
 * A row's text box counts its text at focus, and after each save, as nothing
 * typed, so Cmd+Z there reaches the page once typing is undone.
 */
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import { lineTextHasNoTypingToUndo } from "./lineTextUndo";
import { PageEditorTranscriptEditor } from "./PageEditorTranscriptEditor";

function makeLine(id: string, order: number, text: string): LineResponse {
  return {
    id,
    order,
    baseline: [],
    mask: [],
    points: [],
    line_transcriptions: [
      {
        id: `${id}-tx`,
        transcription_id: "gt",
        transcription_kind: "ground_truth",
        text,
        confidence: null,
      },
    ],
  } as unknown as LineResponse;
}

afterEach(() => {
  window.sessionStorage.clear();
});

describe("PageEditorTranscriptEditor undo baseline", () => {
  it("marks a row's text on focus and again after a save", async () => {
    const onCommitText = vi.fn(() => Promise.resolve());
    render(
      <PageEditorTranscriptEditor
        lines={[makeLine("line-a", 0, "abc")]}
        selectedSegmentId={null}
        hoveredSegmentId={null}
        onSelectSegment={() => {}}
        onHoverSegment={() => {}}
        onFocusSegment={() => {}}
        onCommitText={onCommitText}
        onClose={() => {}}
      />,
    );
    const box = screen.getByLabelText("Segment 1 text") as HTMLTextAreaElement;
    expect(lineTextHasNoTypingToUndo(box)).toBe(false);

    box.focus();
    expect(lineTextHasNoTypingToUndo(box)).toBe(true);

    fireEvent.change(box, { target: { value: "abcd " } });
    expect(lineTextHasNoTypingToUndo(box)).toBe(false);

    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    await waitFor(() => expect(box.value).toBe("abcd"));
    expect(lineTextHasNoTypingToUndo(box)).toBe(true);
  });

  it("clears in-row undo history after save so Cmd+Z bubbles to page undo", async () => {
    const onCommitText = vi.fn(() => Promise.resolve());
    const windowUndo = vi.fn();
    const onWindowKeyDown = (event: KeyboardEvent) => {
      if (!event.defaultPrevented && event.metaKey && event.key === "z") {
        windowUndo();
      }
    };
    window.addEventListener("keydown", onWindowKeyDown);
    try {
      render(
        <PageEditorTranscriptEditor
          lines={[makeLine("line-a", 0, "abc")]}
          selectedSegmentId={null}
          hoveredSegmentId={null}
          onSelectSegment={() => {}}
          onHoverSegment={() => {}}
          onFocusSegment={() => {}}
          onCommitText={onCommitText}
          onClose={() => {}}
        />,
      );
      const box = screen.getByLabelText(
        "Segment 1 text",
      ) as HTMLTextAreaElement;
      box.focus();
      fireEvent.change(box, { target: { value: "abcd" } });
      fireEvent.change(box, { target: { value: "abcde" } });

      // While unsaved, Cmd+Z undoes in-row typing first and does NOT bubble.
      fireEvent.keyDown(box, { key: "z", metaKey: true });
      expect(box.value).toBe("abcd");
      expect(windowUndo).not.toHaveBeenCalled();

      // Commit the edit.
      fireEvent.keyDown(box, { key: "Enter", metaKey: true });
      await waitFor(() => expect(onCommitText).toHaveBeenCalledTimes(1));

      // Now Cmd+Z must NOT restore pre-save "abc" locally; it bubbles to page undo.
      fireEvent.keyDown(box, { key: "z", metaKey: true });
      expect(box.value).toBe("abcd");
      expect(windowUndo).toHaveBeenCalledTimes(1);
    } finally {
      window.removeEventListener("keydown", onWindowKeyDown);
    }
  });

  it("supports non-Latin layouts (Syriac, Greek, Arabic, Armenian, Coptic) and respects QWERTZ/AZERTY", () => {
    render(
      <PageEditorTranscriptEditor
        lines={[makeLine("line-a", 0, "ܐܒ")]}
        selectedSegmentId={null}
        hoveredSegmentId={null}
        onSelectSegment={() => {}}
        onHoverSegment={() => {}}
        onFocusSegment={() => {}}
        onCommitText={() => Promise.resolve()}
        onClose={() => {}}
      />,
    );
    const box = screen.getByLabelText("Segment 1 text") as HTMLTextAreaElement;
    box.focus();

    // Non-Latin keys on physical KeyZ undo in-row typing.
    for (const nonLatinKey of ["ܙ", "ζ", "ئ", "զ", "ⲍ"]) {
      fireEvent.change(box, { target: { value: `ܐܒ${nonLatinKey}` } });
      fireEvent.keyDown(box, {
        key: nonLatinKey,
        code: "KeyZ",
        ctrlKey: true,
      });
      expect(box.value).toBe("ܐܒ");
    }

    // QWERTZ: physical KeyZ produces "y" (Redo), NOT Undo.
    fireEvent.change(box, { target: { value: "ܐܒܓ" } });
    fireEvent.keyDown(box, { key: "y", code: "KeyZ", ctrlKey: true });
    expect(box.value).toBe("ܐܒܓ");

    // AZERTY: physical KeyZ produces "w", NOT Undo.
    fireEvent.keyDown(box, { key: "w", code: "KeyZ", ctrlKey: true });
    expect(box.value).toBe("ܐܒܓ");
  });
});
