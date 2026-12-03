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

function line(id: string, order: number, groundTruth: string | null) {
  return {
    id,
    order,
    line_transcriptions:
      groundTruth === null
        ? [
            {
              id: `${id}-model`,
              transcription_id: "model-1",
              transcription_kind: "model",
              text: "model reading",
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

    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalledWith("b"));
    expect(calls).toEqual(["save", "join b"]);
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

    await waitFor(() => expect(onJoinWithPrevious).toHaveBeenCalledWith("b"));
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
});
