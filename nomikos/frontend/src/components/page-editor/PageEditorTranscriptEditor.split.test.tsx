import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import {
  PageEditorTranscriptEditor,
  readStoredDraft,
  useTranscriptDraftResets,
} from "./PageEditorTranscriptEditor";
import type { PageEditorTranscriptEditorProps } from "./PageEditorTranscriptEditor";

function makeLine(id: string, order: number, text: string): LineResponse {
  const top = order * 40;
  const mask: [number, number][] = [
    [10, top],
    [110, top],
    [110, top + 30],
    [10, top + 30],
  ];
  return {
    id,
    order,
    baseline: [
      [10, top + 25],
      [110, top + 25],
    ],
    mask,
    points: mask,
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

function props(
  overrides: Partial<PageEditorTranscriptEditorProps> = {},
): PageEditorTranscriptEditorProps {
  return {
    lines: [makeLine("line-a", 0, "abc def"), makeLine("line-b", 1, "second")],
    selectedSegmentId: null,
    hoveredSegmentId: null,
    onSelectSegment: () => {},
    onHoverSegment: () => {},
    onFocusSegment: () => {},
    onCommitText: () => Promise.resolve(),
    onClose: () => {},
    ...overrides,
  };
}

function textarea(label: string): HTMLTextAreaElement {
  return screen.getByLabelText(label) as HTMLTextAreaElement;
}

afterEach(() => {
  window.sessionStorage.clear();
});

describe("PageEditorTranscriptEditor caret split", () => {
  it("Cmd+Shift+Enter splits at the caret with the row's current text", async () => {
    const onSplitLine = vi.fn(() => Promise.resolve(true));
    const onCommitText = vi.fn(() => Promise.resolve());
    render(
      <PageEditorTranscriptEditor {...props({ onSplitLine, onCommitText })} />,
    );
    const first = textarea("Segment 1 text");
    first.focus();
    fireEvent.change(first, { target: { value: "abc defg" } });
    first.setSelectionRange(4, 4);
    fireEvent.keyDown(first, { key: "Enter", metaKey: true, shiftKey: true });

    await waitFor(() =>
      expect(onSplitLine).toHaveBeenCalledWith("line-a", 4, "abc defg"),
    );
    expect(onCommitText).not.toHaveBeenCalled();
  });

  it("plain Cmd+Enter saves and does not split", async () => {
    const onSplitLine = vi.fn(() => Promise.resolve(true));
    const onCommitText = vi.fn(() => Promise.resolve());
    render(
      <PageEditorTranscriptEditor {...props({ onSplitLine, onCommitText })} />,
    );
    const first = textarea("Segment 1 text");
    first.focus();
    fireEvent.change(first, { target: { value: "abc xyz" } });
    first.setSelectionRange(3, 3);
    fireEvent.keyDown(first, { key: "Enter", metaKey: true });

    await waitFor(() => expect(onCommitText).toHaveBeenCalled());
    expect(onSplitLine).not.toHaveBeenCalled();
  });

  it("ignores the chord with the caret at the end or a selection", () => {
    const onSplitLine = vi.fn(() => Promise.resolve(true));
    render(<PageEditorTranscriptEditor {...props({ onSplitLine })} />);
    const first = textarea("Segment 1 text");
    first.setSelectionRange(7, 7);
    fireEvent.keyDown(first, { key: "Enter", ctrlKey: true, shiftKey: true });
    first.setSelectionRange(1, 3);
    fireEvent.keyDown(first, { key: "Enter", ctrlKey: true, shiftKey: true });

    expect(onSplitLine).not.toHaveBeenCalled();
  });

  it("a draft reset drops the row's unsaved text and shows the server's", () => {
    function Harness({ lines }: { lines: LineResponse[] }) {
      const { draftResets, discardDrafts } = useTranscriptDraftResets();
      return (
        <>
          <button type="button" onClick={() => discardDrafts(["line-a"])}>
            reset
          </button>
          <PageEditorTranscriptEditor {...props({ lines, draftResets })} />
        </>
      );
    }
    const view = render(<Harness lines={[makeLine("line-a", 0, "abc def")]} />);
    fireEvent.change(textarea("Segment 1 text"), {
      target: { value: "abc def unsaved" },
    });
    expect(readStoredDraft("line-a")).not.toBeNull();

    view.rerender(<Harness lines={[makeLine("line-a", 0, "abc")]} />);
    // Without a reset, the edited row keeps its draft over the new text.
    expect(textarea("Segment 1 text").value).toBe("abc def unsaved");

    fireEvent.click(screen.getByText("reset"));
    expect(textarea("Segment 1 text").value).toBe("abc");
    expect(readStoredDraft("line-a")).toBeNull();
  });
});
