/**
 * Backspace at the very start of a row joins its line onto the previous one:
 * both drafts saved first, the pair named in reading order, the caret left
 * where the later line's text begins.
 */
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import {
  PageEditorTranscriptEditor,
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

type JoinMock = (lineId: string) => Promise<string | null>;

/**
 * The page's side of a join, as useSegmentEdits does it: the server joins the
 * two texts with a space onto the earlier line, the list is replaced and both
 * rows start over from the server's text.
 */
function Harness({
  onCommitText,
  join,
}: {
  onCommitText: PageEditorTranscriptEditorProps["onCommitText"];
  join?: JoinMock;
}) {
  const [lines, setLines] = useState(() => [
    makeLine("line-a", 0, "abc def"),
    makeLine("line-b", 1, "second"),
  ]);
  const texts = useState(() => new Map<string, string>())[0];
  const { draftResets, discardDrafts } = useTranscriptDraftResets();
  const commit: PageEditorTranscriptEditorProps["onCommitText"] = async (
    lineId,
    text,
    previousText,
    tags,
  ) => {
    await onCommitText(lineId, text, previousText, tags);
    texts.set(lineId, text);
  };
  const onJoinWithPrevious = async (lineId: string) => {
    const survivor = await (join ?? (() => Promise.resolve("line-a")))(lineId);
    if (survivor === null) return null;
    const joined = ["line-a", "line-b"]
      .map(
        (id) =>
          texts.get(id) ??
          lines.find((l) => l.id === id)!.line_transcriptions![0].text,
      )
      .join(" ");
    setLines([makeLine("line-a", 0, joined)]);
    discardDrafts(["line-a", "line-b"]);
    return survivor;
  };
  return (
    <PageEditorTranscriptEditor
      lines={lines}
      selectedSegmentId={null}
      hoveredSegmentId={null}
      onSelectSegment={() => {}}
      onHoverSegment={() => {}}
      onFocusSegment={() => {}}
      onCommitText={commit}
      onClose={() => {}}
      draftResets={draftResets}
      onJoinWithPrevious={onJoinWithPrevious}
    />
  );
}

function textarea(label: string): HTMLTextAreaElement {
  return screen.getByLabelText(label) as HTMLTextAreaElement;
}

function backspaceAt(box: HTMLTextAreaElement, start: number, end = start) {
  box.focus();
  box.setSelectionRange(start, end);
  return fireEvent.keyDown(box, { key: "Backspace" });
}

afterEach(() => {
  window.sessionStorage.clear();
});

describe("PageEditorTranscriptEditor Backspace join", () => {
  it("saves the row's draft, then joins it to the previous line", async () => {
    const calls: string[] = [];
    const onCommitText = vi.fn(async (lineId: string, text: string) => {
      calls.push(`commit ${lineId} ${text}`);
    });
    const join = vi.fn(async (lineId: string) => {
      calls.push(`join ${lineId}`);
      return "line-a";
    });
    render(<Harness onCommitText={onCommitText} join={join} />);
    const second = textarea("Segment 2 text");
    second.focus();
    fireEvent.change(second, { target: { value: "second!" } });

    const notPrevented = backspaceAt(second, 0);

    expect(notPrevented).toBe(false);
    await waitFor(() => expect(join).toHaveBeenCalledWith("line-b"));
    expect(calls).toEqual(["commit line-b second!", "join line-b"]);
    expect(onCommitText.mock.calls[0].slice(0, 3)).toEqual([
      "line-b",
      "second!",
      "second",
    ]);
  });

  it("waits for the previous row's save before joining", async () => {
    let finishFirst: () => void = () => {};
    const onCommitText = vi.fn(
      (lineId: string) =>
        new Promise<void>((resolve) => {
          if (lineId === "line-a") finishFirst = resolve;
          else resolve();
        }),
    );
    const join = vi.fn(async () => "line-a");
    render(<Harness onCommitText={onCommitText} join={join} />);
    const first = textarea("Segment 1 text");
    first.focus();
    fireEvent.change(first, { target: { value: "abc deff" } });
    // Leaving the row starts its save; it is still out when Backspace lands.
    backspaceAt(textarea("Segment 2 text"), 0);

    await waitFor(() =>
      expect(onCommitText.mock.calls[0]?.slice(0, 3)).toEqual([
        "line-a",
        "abc deff",
        "abc def",
      ]),
    );
    await act(async () => {});
    expect(join).not.toHaveBeenCalled();

    await act(async () => finishFirst());
    await waitFor(() => expect(join).toHaveBeenCalledWith("line-b"));
    await waitFor(() =>
      expect(textarea("Segment 1 text").value).toBe("abc deff second"),
    );
  });

  it("does not join when a draft could not be saved", async () => {
    const onCommitText = vi.fn(() => Promise.reject(new Error("offline")));
    const join = vi.fn(async () => "line-a");
    render(<Harness onCommitText={onCommitText} join={join} />);
    const second = textarea("Segment 2 text");
    second.focus();
    fireEvent.change(second, { target: { value: "second!" } });

    backspaceAt(second, 0);

    await screen.findByRole("alert");
    expect(join).not.toHaveBeenCalled();
    expect(textarea("Segment 2 text").value).toBe("second!");
  });

  it("puts the caret where the joined line's later text begins", async () => {
    render(<Harness onCommitText={() => Promise.resolve()} />);
    const second = textarea("Segment 2 text");
    second.focus();
    fireEvent.change(second, { target: { value: "  second!" } });

    backspaceAt(second, 0);

    await waitFor(() =>
      expect(textarea("Segment 1 text").value).toBe("abc def second!"),
    );
    const merged = textarea("Segment 1 text");
    await waitFor(() => expect(document.activeElement).toBe(merged));
    expect(merged.selectionStart).toBe("abc def ".length);
    expect(merged.selectionEnd).toBe("abc def ".length);
    expect(screen.queryByLabelText("Segment 2 text")).toBeNull();
  });

  it("does nothing special on the first line", async () => {
    const join = vi.fn(async () => "line-a");
    render(<Harness onCommitText={() => Promise.resolve()} join={join} />);

    const notPrevented = backspaceAt(textarea("Segment 1 text"), 0);
    await act(async () => {});

    expect(notPrevented).toBe(true);
    expect(join).not.toHaveBeenCalled();
  });

  it("leaves Backspace alone past the start or over a selection", async () => {
    const join = vi.fn(async () => "line-a");
    const onCommitText = vi.fn(() => Promise.resolve());
    render(<Harness onCommitText={onCommitText} join={join} />);
    const second = textarea("Segment 2 text");

    const results = [backspaceAt(second, 2), backspaceAt(second, 0, 3)];
    await act(async () => {});

    expect(results).toEqual([true, true]);
    expect(join).not.toHaveBeenCalled();
    expect(onCommitText).not.toHaveBeenCalled();
  });

  function slowJoin() {
    let settle: (survivor: string | null) => void = () => {};
    const join = vi.fn(
      () =>
        new Promise<string | null>((resolve) => {
          settle = resolve;
        }),
    );
    return { join, settle: (survivor: string | null) => settle(survivor) };
  }

  it("locks both rows while the join is out, then shows the merged line", async () => {
    const { join, settle } = slowJoin();
    render(<Harness onCommitText={() => Promise.resolve()} join={join} />);
    const first = textarea("Segment 1 text");
    const second = textarea("Segment 2 text");

    backspaceAt(second, 0);
    await waitFor(() => expect(join).toHaveBeenCalledTimes(1));
    for (const box of [first, second]) {
      expect(box.readOnly).toBe(true);
      expect(box.getAttribute("aria-busy")).toBe("true");
    }
    fireEvent.change(second, { target: { value: "typed meanwhile" } });
    fireEvent.change(first, { target: { value: "typed meanwhile" } });
    backspaceAt(second, 0);
    await act(async () => {});

    expect(second.value).toBe("second");
    expect(first.value).toBe("abc def");
    expect(join).toHaveBeenCalledTimes(1);

    await act(async () => settle("line-a"));
    await waitFor(() =>
      expect(textarea("Segment 1 text").value).toBe("abc def second"),
    );
    const merged = textarea("Segment 1 text");
    await waitFor(() => expect(document.activeElement).toBe(merged));
    expect(merged.selectionStart).toBe("abc def ".length);
    expect(merged.readOnly).toBe(false);
    expect(merged.getAttribute("aria-busy")).toBeNull();
  });

  it("unlocks both rows, text unchanged, when the join fails", async () => {
    const { join, settle } = slowJoin();
    render(<Harness onCommitText={() => Promise.resolve()} join={join} />);
    const second = textarea("Segment 2 text");
    second.focus();
    fireEvent.change(second, { target: { value: "second!" } });

    backspaceAt(second, 0);
    await waitFor(() => expect(join).toHaveBeenCalled());
    await act(async () => settle(null));

    const first = textarea("Segment 1 text");
    expect(first.value).toBe("abc def");
    expect(textarea("Segment 2 text").value).toBe("second!");
    for (const box of [first, textarea("Segment 2 text")]) {
      expect(box.readOnly).toBe(false);
      expect(box.getAttribute("aria-busy")).toBeNull();
    }
    fireEvent.change(textarea("Segment 2 text"), {
      target: { value: "second!!" },
    });
    expect(textarea("Segment 2 text").value).toBe("second!!");
  });
});
