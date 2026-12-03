import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import { NO_TAGS, type ProjectTag, type TagsState } from "./hooks/useTags";
import { PageEditorTranscriptEditor } from "./PageEditorTranscriptEditor";
import type { PageEditorTranscriptEditorProps } from "./PageEditorTranscriptEditor";
import { TagsContext } from "./tagsContext";
import type { TextSpan } from "./textSpans";

// "𝔄" is one code point but two UTF-16 units, so offsets taken straight
// from the textarea would be one too many after it.
const TEXT = "𝔄bc def";

const PERSON: ProjectTag = {
  id: "t-person",
  project_id: "p1",
  kind: "text",
  key: "person",
  name: "person",
  color: "#2563eb",
  created_at: "2026-12-02T00:00:00Z",
};

const TAGS: TagsState = {
  ...NO_TAGS,
  enabled: true,
  structure: [],
  text: [PERSON],
  byId: new Map([[PERSON.id, PERSON]]),
  ensureTag: async () => PERSON,
};

function line(spans: TextSpan[]): LineResponse {
  return {
    id: "line-a",
    order: 0,
    baseline: [],
    mask: [],
    points: [],
    line_transcriptions: [
      {
        id: "gt-row",
        transcription_id: "gt",
        transcription_kind: "ground_truth",
        text: TEXT,
        confidence: null,
        text_tags: spans,
      },
    ],
  } as unknown as LineResponse;
}

function renderEditor(
  spans: TextSpan[],
  onSplitLine?: PageEditorTranscriptEditorProps["onSplitLine"],
) {
  const onCommitText = vi.fn<PageEditorTranscriptEditorProps["onCommitText"]>(
    () => Promise.resolve(),
  );
  render(
    <TagsContext.Provider value={TAGS}>
      <PageEditorTranscriptEditor
        lines={[line(spans)]}
        selectedSegmentId="line-a"
        hoveredSegmentId={null}
        onSelectSegment={() => {}}
        onHoverSegment={() => {}}
        onFocusSegment={() => {}}
        onCommitText={onCommitText}
        onClose={() => {}}
        onSplitLine={onSplitLine}
      />
    </TagsContext.Provider>,
  );
  const box = screen.getByLabelText("Segment 1 text") as HTMLTextAreaElement;
  return { box, onCommitText };
}

describe("PageEditorTranscriptEditor inline tags", () => {
  it("tags the selected letters with Ctrl+K and saves code point offsets", async () => {
    const { box, onCommitText } = renderEditor([]);
    box.focus();
    // "def" is UTF-16 5..8, code points 4..7.
    box.setSelectionRange(5, 8);
    fireEvent.select(box);
    fireEvent.keyDown(box, { key: "k", code: "KeyK", ctrlKey: true });
    const picker = screen.getByRole("combobox", {
      name: "Tag the selected text",
    });
    fireEvent.change(picker, { target: { value: "pers" } });
    fireEvent.keyDown(picker, { key: "Enter" });

    await waitFor(() => expect(onCommitText).toHaveBeenCalledTimes(1));
    expect(onCommitText).toHaveBeenCalledWith("line-a", TEXT, TEXT, [
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
    const run = document.querySelector(".pe-tag-mirror .pe-tag-run");
    expect(run?.textContent).toBe("def");
  });

  it("shifts stored spans as text is typed and sends them with the save", async () => {
    const { box, onCommitText } = renderEditor([
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
    box.focus();
    fireEvent.change(box, { target: { value: `X${TEXT}` } });
    expect(
      document.querySelector(".pe-tag-mirror .pe-tag-run")?.textContent,
    ).toBe("def");
    fireEvent.blur(box);

    await waitFor(() => expect(onCommitText).toHaveBeenCalledTimes(1));
    expect(onCommitText).toHaveBeenCalledWith("line-a", `X${TEXT}`, TEXT, [
      { tag_id: "t-person", offset: 5, length: 3 },
    ]);
  });

  it("removes the tag under the caret from its chip", async () => {
    const { box, onCommitText } = renderEditor([
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
    box.focus();
    box.setSelectionRange(6, 6);
    fireEvent.select(box);
    fireEvent.click(screen.getByRole("button", { name: "Remove tag person" }));

    await waitFor(() => expect(onCommitText).toHaveBeenCalledTimes(1));
    expect(onCommitText).toHaveBeenCalledWith("line-a", TEXT, TEXT, []);
  });
});

describe("PageEditorTranscriptEditor tags beside the caret split", () => {
  it("keeps Cmd+Shift+Enter splitting and Cmd+K tagging in one row", async () => {
    const onSplitLine = vi.fn(() => Promise.resolve(true));
    const { box } = renderEditor(
      [{ tag_id: "t-person", offset: 4, length: 3 }],
      onSplitLine,
    );
    expect(
      document.querySelector(".pe-tag-mirror .pe-tag-run")?.textContent,
    ).toBe("def");
    box.focus();
    box.setSelectionRange(5, 8);
    fireEvent.select(box);
    fireEvent.keyDown(box, { key: "k", code: "KeyK", metaKey: true });
    expect(
      screen.getByRole("combobox", { name: "Tag the selected text" }),
    ).toBeTruthy();
    expect(onSplitLine).not.toHaveBeenCalled();

    box.focus();
    box.setSelectionRange(4, 4);
    fireEvent.keyDown(box, { key: "Enter", metaKey: true, shiftKey: true });
    await waitFor(() =>
      expect(onSplitLine).toHaveBeenCalledWith("line-a", 4, TEXT),
    );
  });
});
