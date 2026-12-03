/**
 * Backspace at the start of the strip's box joins the open line onto the
 * previous one, saving a typed draft first so the server joins it.
 */
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import { PageEditorTranscriptionStrip } from "./PageEditorTranscriptionStrip";

type Props = Parameters<typeof PageEditorTranscriptionStrip>[0];

function line(
  id: string,
  order: number,
  groundTruth: string | null,
  layer = "model-1",
  reading = "model reading",
) {
  return {
    id,
    order,
    line_transcriptions:
      groundTruth === null
        ? [
            {
              id: `${id}-model`,
              transcription_id: layer,
              transcription_kind: "model",
              text: reading,
              confidence: 0.9,
            },
          ]
        : [
            {
              id: `${id}-gt`,
              transcription_id: "gt",
              transcription_kind: "ground_truth",
              text: groundTruth,
              confidence: null,
            },
          ],
  } as unknown as LineResponse;
}

function props(overrides: Partial<Props> = {}): Props {
  const lines = overrides.lines ?? [
    line("a", 0, "first"),
    line("b", 1, "second"),
  ];
  const selected = lines.find(
    (l) => l.id === (overrides.selectedSegmentId ?? "b"),
  )!;
  return {
    visible: true,
    transcriptionLayers: [],
    selectedTranscriptionLayerId: null,
    onSelectTranscriptionLayer: () => {},
    selectedSegmentNumber: lines.indexOf(selected) + 1,
    selectedSegment: selected,
    selectedTranscriptionLayer: null,
    approvedTextDraft: "second",
    onApprovedTextDraftChange: () => {},
    onSaveText: vi.fn(() => Promise.resolve(true)),
    onApproveModelReading: vi.fn(() => Promise.resolve(true)),
    onRunSegmentOcr: () => {},
    onNavigateSegment: () => {},
    onDismiss: () => {},
    lines,
    selectedSegmentId: "b",
    transcribeModels: [],
    selectedTranscribeModelId: null,
    onSelectedTranscribeModelIdChange: () => {},
    ocrRunning: false,
    ...overrides,
  };
}

function backspaceAtStart() {
  const box = document.getElementById("strip-edit") as HTMLTextAreaElement;
  box.focus();
  box.setSelectionRange(0, 0);
  return fireEvent.keyDown(box, { key: "Backspace" });
}

describe("PageEditorTranscriptionStrip Backspace join", () => {
  it("saves a typed draft, then joins the line to the previous one", async () => {
    const calls: string[] = [];
    const onSaveText = vi.fn(async () => {
      calls.push("save");
      return true;
    });
    const onJoinWithPrevious = vi.fn(async (lineId: string) => {
      calls.push(`join ${lineId}`);
      return "a";
    });
    render(
      <PageEditorTranscriptionStrip
        {...props({
          approvedTextDraft: "second!",
          onSaveText,
          onJoinWithPrevious,
        })}
      />,
    );

    expect(backspaceAtStart()).toBe(false);

    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalled());
    expect(calls).toEqual(["save", "join b"]);
    expect(onJoinWithPrevious).toHaveBeenCalledWith("b", {
      previous: { groundTruth: true, text: "first", layerId: null },
      current: { groundTruth: true, text: "second!", layerId: null },
    });
  });

  it("joins without saving when the draft is what is stored", async () => {
    const onSaveText = vi.fn(() => Promise.resolve(true));
    const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
    render(
      <PageEditorTranscriptionStrip
        {...props({ onSaveText, onJoinWithPrevious })}
      />,
    );

    backspaceAtStart();

    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalled());
    expect(onJoinWithPrevious.mock.calls[0][0]).toBe("b");
    expect(onSaveText).not.toHaveBeenCalled();
  });

  it("does not join when the save fails", async () => {
    const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
    render(
      <PageEditorTranscriptionStrip
        {...props({
          approvedTextDraft: "second!",
          onSaveText: () => Promise.resolve(false),
          onJoinWithPrevious,
        })}
      />,
    );

    backspaceAtStart();
    await act(async () => {});

    expect(onJoinWithPrevious).not.toHaveBeenCalled();
  });

  it("does nothing special on the first line", async () => {
    const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
    render(
      <PageEditorTranscriptionStrip
        {...props({
          selectedSegmentId: "a",
          approvedTextDraft: "first",
          onJoinWithPrevious,
        })}
      />,
    );

    expect(backspaceAtStart()).toBe(true);
    await act(async () => {});
    expect(onJoinWithPrevious).not.toHaveBeenCalled();
  });

  it("puts the caret at the join point once the survivor opens", async () => {
    const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
    const view = render(
      <PageEditorTranscriptionStrip {...props({ onJoinWithPrevious })} />,
    );

    backspaceAtStart();
    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalled());
    // The page selects the survivor with the joined text.
    const joined = [line("a", 0, "first second")];
    view.rerender(
      <PageEditorTranscriptionStrip
        {...props({
          lines: joined,
          selectedSegmentId: "a",
          approvedTextDraft: "first second",
          onJoinWithPrevious,
        })}
      />,
    );

    const box = screen.getByLabelText(
      "Ground truth text for selected Segment",
    ) as HTMLTextAreaElement;
    await waitFor(() => expect(box.selectionStart).toBe("first ".length));
    expect(document.activeElement).toBe(box);
  });

  it.each([
    [
      "previous model-only, current Ground truth",
      [line("a", 0, null), line("b", 1, "second")],
      "second",
      {
        previous: {
          groundTruth: false,
          text: "model reading",
          layerId: "model-1",
        },
        current: { groundTruth: true, text: "second", layerId: null },
      },
    ],
    [
      "previous Ground truth, current model-only",
      [line("a", 0, "first"), line("b", 1, null)],
      "model reading",
      {
        previous: { groundTruth: true, text: "first", layerId: null },
        current: {
          groundTruth: false,
          text: "model reading",
          layerId: "model-1",
        },
      },
    ],
  ])(
    "%s: tells the join what each line shows, approving nothing",
    async (_name, lines, draft, sides) => {
      const onSaveText = vi.fn(() => Promise.resolve(true));
      const onApproveModelReading = vi.fn(() => Promise.resolve(true));
      const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
      render(
        <PageEditorTranscriptionStrip
          {...props({
            lines,
            approvedTextDraft: draft,
            onSaveText,
            onApproveModelReading,
            onJoinWithPrevious,
          })}
        />,
      );

      backspaceAtStart();

      await waitFor(() =>
        expect(onJoinWithPrevious).toHaveBeenCalledWith("b", sides),
      );
      expect(onSaveText).not.toHaveBeenCalled();
      expect(onApproveModelReading).not.toHaveBeenCalled();
    },
  );

  it("takes no typing and no second join while the join is out", async () => {
    let settle: (survivor: string | null) => void = () => {};
    const onJoinWithPrevious = vi.fn(
      () =>
        new Promise<string | null>((resolve) => {
          settle = resolve;
        }),
    );
    const onApprovedTextDraftChange = vi.fn();
    const view = render(
      <PageEditorTranscriptionStrip
        {...props({ onJoinWithPrevious, onApprovedTextDraftChange })}
      />,
    );

    backspaceAtStart();
    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalledTimes(1));
    const box = document.getElementById("strip-edit") as HTMLTextAreaElement;
    expect(box.readOnly).toBe(true);
    expect(box.getAttribute("aria-busy")).toBe("true");
    fireEvent.change(box, { target: { value: "typed meanwhile" } });
    backspaceAtStart();
    await act(async () => {});

    expect(onApprovedTextDraftChange).not.toHaveBeenCalled();
    expect(box.value).toBe("second");
    expect(onJoinWithPrevious).toHaveBeenCalledTimes(1);

    await act(async () => settle("a"));
    view.rerender(
      <PageEditorTranscriptionStrip
        {...props({
          lines: [line("a", 0, "first second")],
          selectedSegmentId: "a",
          approvedTextDraft: "first second",
          onJoinWithPrevious,
          onApprovedTextDraftChange,
        })}
      />,
    );
    const merged = document.getElementById("strip-edit") as HTMLTextAreaElement;
    expect(merged.value).toBe("first second");
    await waitFor(() => expect(merged.selectionStart).toBe("first ".length));
    expect(merged.readOnly).toBe(false);
    expect(merged.getAttribute("aria-busy")).toBeNull();
  });

  it("is editable again, text unchanged, when the join fails", async () => {
    let settle: (survivor: string | null) => void = () => {};
    const onJoinWithPrevious = vi.fn(
      () =>
        new Promise<string | null>((resolve) => {
          settle = resolve;
        }),
    );
    render(<PageEditorTranscriptionStrip {...props({ onJoinWithPrevious })} />);

    backspaceAtStart();
    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalled());
    await act(async () => settle(null));

    const box = document.getElementById("strip-edit") as HTMLTextAreaElement;
    expect(box.readOnly).toBe(false);
    expect(box.getAttribute("aria-busy")).toBeNull();
    expect(box.value).toBe("second");
  });

  it("tells the join each model-only line's layer when they differ", async () => {
    const onApproveModelReading = vi.fn(() => Promise.resolve(true));
    const onJoinWithPrevious = vi.fn(() => Promise.resolve("a"));
    render(
      <PageEditorTranscriptionStrip
        {...props({
          lines: [
            line("a", 0, null, "model-1", "old reading"),
            line("b", 1, null, "model-2", "new reading"),
          ],
          approvedTextDraft: "new reading",
          onApproveModelReading,
          onJoinWithPrevious,
        })}
      />,
    );

    backspaceAtStart();

    await waitFor(() =>
      expect(onJoinWithPrevious).toHaveBeenCalledWith("b", {
        previous: {
          groundTruth: false,
          text: "old reading",
          layerId: "model-1",
        },
        current: {
          groundTruth: false,
          text: "new reading",
          layerId: "model-2",
        },
      }),
    );
    expect(onApproveModelReading).not.toHaveBeenCalled();
  });
});
