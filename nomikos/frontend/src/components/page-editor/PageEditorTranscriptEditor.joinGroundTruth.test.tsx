/**
 * Backspace-join between a Ground truth line and a model-only one, through
 * the real useSegmentEdits against a small fake server that joins texts the
 * way line_text.join_onto does: Ground truth with Ground truth, each model
 * layer with itself. Without saving the model reading first, the joined row
 * would show only the Ground truth half.
 */
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import { useSegmentEdits } from "./hooks/useSegmentEdits";
import { PageEditorTranscriptEditor } from "./PageEditorTranscriptEditor";

type Stored = {
  id: string;
  order: number;
  gt: string | null;
  /** Model readings by layer id. */
  models: Record<string, string>;
};

const server = vi.hoisted(() => ({
  rows: [] as Stored[],
  calls: [] as string[],
}));

function toResponse(row: Stored): LineResponse {
  const transcriptions = [];
  for (const [layer, text] of Object.entries(row.models)) {
    transcriptions.push({
      id: `${row.id}-${layer}`,
      transcription_id: layer,
      transcription_kind: "model",
      text,
      confidence: 0.9,
    });
  }
  if (row.gt !== null) {
    transcriptions.push({
      id: `${row.id}-gt`,
      transcription_id: "gt",
      transcription_kind: "ground_truth",
      text: row.gt,
      confidence: null,
    });
  }
  return {
    id: row.id,
    order: row.order,
    baseline: [],
    mask: [],
    points: [],
    line_transcriptions: transcriptions,
  } as unknown as LineResponse;
}

function listed(): LineResponse[] {
  return [...server.rows].sort((a, b) => a.order - b.order).map(toResponse);
}

function joined(texts: (string | null)[]): string | null {
  const pieces = texts.filter((text): text is string => Boolean(text?.trim()));
  return pieces.length ? pieces.map((text) => text.trim()).join(" ") : null;
}

vi.mock("../../api/client", () => ({
  api: {
    createPartHistorySnapshot: vi.fn(async () => ({ id: "snap-1" })),
    getPagePairing: vi.fn(async () => ({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 0, percent: 0 },
    })),
    mergePartLines: vi.fn(
      async (_p: string, _d: string, _part: string, ids: string[]) => {
        server.calls.push("merge");
        const selected = server.rows
          .filter((row) => ids.includes(row.id))
          .sort((a, b) => a.order - b.order);
        const survivor = selected.find((row) => row.gt?.trim()) ?? selected[0];
        survivor.gt = joined(selected.map((row) => row.gt));
        const layers = new Set(
          selected.flatMap((row) => Object.keys(row.models)),
        );
        survivor.models = Object.fromEntries(
          [...layers].map((layer) => [
            layer,
            joined(selected.map((row) => row.models[layer] ?? null)) ?? "",
          ]),
        );
        survivor.order = selected[0].order;
        server.rows = server.rows.filter(
          (row) => row === survivor || !ids.includes(row.id),
        );
        return listed();
      },
    ),
  },
}));
vi.mock("../../api/resources", () => ({
  invalidateAfter: { partContentChanged: vi.fn() },
}));

function Harness() {
  const [lines, setLines] = useState(listed);
  const commitLineText = async (id: string, text: string) => {
    server.calls.push(`save ${id} ${text}`);
    const row = server.rows.find((candidate) => candidate.id === id)!;
    row.gt = text;
    setLines(listed());
  };
  const segmentEdits = useSegmentEdits({
    projectId: "project-1",
    documentId: "document-1",
    partId: "part-1",
    lines,
    setLines,
    setTextLines: () => {},
    setPairingProgress: () => {},
    setLineError: () => {},
    pairing: {
      commitLineText,
      selectMergedSurvivor: () => {},
      selectedSegmentIds: [],
      selectedSegmentId: null,
    } as never,
    onLinesReplaced: () => {},
    editRevision: 0,
  });
  return (
    <PageEditorTranscriptEditor
      lines={lines}
      selectedSegmentId={null}
      hoveredSegmentId={null}
      onSelectSegment={() => {}}
      onHoverSegment={() => {}}
      onFocusSegment={() => {}}
      onCommitText={(id, text) => commitLineText(id, text)}
      onClose={() => {}}
      draftResets={segmentEdits.draftResets}
      onJoinWithPrevious={segmentEdits.joinWithPrevious}
    />
  );
}

function textarea(label: string): HTMLTextAreaElement {
  return screen.getByLabelText(label) as HTMLTextAreaElement;
}

beforeEach(() => {
  server.calls = [];
});

afterEach(() => {
  window.sessionStorage.clear();
});

describe("PageEditorTranscriptEditor join of Ground truth and a model reading", () => {
  it.each([
    [
      "previous Ground truth, current model-only",
      { gt: "first line", models: { m1: "frst line" } },
      { gt: null, models: { m1: "model second" } },
      "save b model second",
    ],
    [
      "previous model-only, current Ground truth",
      { gt: null, models: { m1: "model first" } },
      { gt: "second line", models: { m1: "secnd line" } },
      "save a model first",
    ],
  ])("%s: both texts end up in the joined row", async (_name, a, b, save) => {
    server.rows = [
      { id: "a", order: 0, ...a },
      { id: "b", order: 1, ...b },
    ];
    render(<Harness />);
    const second = textarea("Segment 2 text");
    const shownSecond = second.value;
    second.focus();
    second.setSelectionRange(0, 0);

    fireEvent.keyDown(second, { key: "Backspace" });

    await waitFor(() => expect(server.calls).toContain("merge"));
    expect(server.calls).toEqual([save, "merge"]);
    const merged = textarea("Segment 1 text");
    const shownFirst = a.gt ?? a.models.m1;
    await waitFor(() =>
      expect(merged.value).toBe(`${shownFirst} ${shownSecond}`),
    );
    expect(screen.queryByLabelText("Segment 2 text")).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(merged));
    expect(merged.selectionStart).toBe(`${shownFirst} `.length);
  });

  it("joins two model-only lines on one layer without saving either", async () => {
    server.rows = [
      { id: "a", order: 0, gt: null, models: { m1: "one" } },
      { id: "b", order: 1, gt: null, models: { m1: "two" } },
    ];
    render(<Harness />);
    const second = textarea("Segment 2 text");
    second.focus();
    second.setSelectionRange(0, 0);

    fireEvent.keyDown(second, { key: "Backspace" });

    await waitFor(() =>
      expect(textarea("Segment 1 text").value).toBe("one two"),
    );
    expect(server.calls).toEqual(["merge"]);
  });

  it("saves both readings first when two model-only lines show different layers", async () => {
    server.rows = [
      { id: "a", order: 0, gt: null, models: { m1: "one" } },
      { id: "b", order: 1, gt: null, models: { m2: "two" } },
    ];
    render(<Harness />);
    const second = textarea("Segment 2 text");
    second.focus();
    second.setSelectionRange(0, 0);

    fireEvent.keyDown(second, { key: "Backspace" });

    await waitFor(() =>
      expect(textarea("Segment 1 text").value).toBe("one two"),
    );
    expect(server.calls).toEqual(["save a one", "save b two", "merge"]);
    const merged = textarea("Segment 1 text");
    await waitFor(() => expect(document.activeElement).toBe(merged));
    expect(merged.selectionStart).toBe("one ".length);
  });
});
