import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  DOCUMENT,
  flushPageEditorEffects,
  line,
  mockedApi,
  renderPageEditor,
  resetPageEditorApiMocks,
} from "./testSupport";

describe("PageEditorPlaceholderPage unified Undo/Redo", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    resetPageEditorApiMocks();
  });

  afterEach(async () => {
    await flushPageEditorEffects();
    localStorage.clear();
    sessionStorage.clear();
  });

  it("undoes and redoes committed transcript text edits from next row and from canvas", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        id: "line-1",
        order: 0,
        line_transcriptions: [
          {
            id: "tx-1",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "first original",
            confidence: null,
            character_confidences: null,
          },
        ],
      }),
      line({
        id: "line-2",
        order: 1,
        points: [
          [10, 60],
          [80, 60],
          [80, 90],
          [10, 90],
        ],
        line_transcriptions: [
          {
            id: "tx-2",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "second original",
            confidence: null,
            character_confidences: null,
          },
        ],
      }),
    ]);
    mockedApi.updateGroundTruthLineText.mockImplementation(
      async (_p, _d, transcriptionId, lineId, payload) => ({
        id: `tx-${lineId}`,
        transcription_id: transcriptionId,
        transcription_kind: "ground_truth" as const,
        text: payload.text,
        confidence: null,
        character_confidences: null,
      }),
    );

    renderPageEditor();

    const row1 = (await screen.findByLabelText(
      "Segment 1 text",
    )) as HTMLTextAreaElement;
    const row2 = screen.getByLabelText("Segment 2 text") as HTMLTextAreaElement;
    expect(row1.value).toBe("first original");

    // Edit line 1 and press Enter (commits and moves focus to line 2).
    fireEvent.focus(row1);
    fireEvent.change(row1, { target: { value: "first edited" } });
    fireEvent.keyDown(row1, { key: "Enter" });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "first edited", previous_text: "first original" },
      );
    });
    await waitFor(() => expect(document.activeElement).toBe(row2));

    // Press Cmd+Z while focused on row 2 -> undoes line 1's committed edit.
    fireEvent.keyDown(row2, { key: "z", metaKey: true });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "first original" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("first original"));

    // Click canvas segment and press Ctrl+Y (Redo) -> restores "first edited".
    const seg1 = screen.getByRole("button", { name: /^Segment 1/ });
    fireEvent.click(seg1);
    fireEvent.keyDown(seg1, { key: "y", ctrlKey: true });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "first edited" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("first edited"));

    // Press Ctrl+Z from canvas -> reverts back to "first original".
    fireEvent.click(seg1);
    fireEvent.keyDown(seg1, { key: "z", ctrlKey: true });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "first original" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("first original"));
  });

  it("undoes and redoes a mixed chronological sequence: move line -> edit text -> Cmd+Z undoes text -> Cmd+Z undoes move", async () => {
    const initialPoints: [number, number][] = [
      [10, 10],
      [60, 10],
      [60, 40],
      [10, 40],
    ];
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        id: "line-1",
        order: 0,
        points: initialPoints,
        line_transcriptions: [
          {
            id: "tx-1",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "before text",
            confidence: null,
            character_confidences: null,
          },
        ],
      }),
    ]);
    mockedApi.patchPartLine.mockImplementation(
      async (_p, _d, _part, lineId, payload) =>
        line({
          id: lineId,
          order: 0,
          points: payload.points ?? initialPoints,
        }),
    );
    mockedApi.updateGroundTruthLineText.mockImplementation(
      async (_p, _d, transcriptionId, lineId, payload) => ({
        id: `tx-${lineId}`,
        transcription_id: transcriptionId,
        transcription_kind: "ground_truth" as const,
        text: payload.text,
        confidence: null,
        character_confidences: null,
      }),
    );

    renderPageEditor();

    // 1. Select Segment 1 on canvas and nudge it right (ArrowRight).
    const seg1 = await screen.findByRole("button", { name: /^Segment 1/ });
    fireEvent.click(seg1);
    fireEvent.keyDown(window, { key: "ArrowRight" });

    await waitFor(() => {
      expect(mockedApi.patchPartLine).toHaveBeenCalledTimes(1);
    });
    const movedPoints = mockedApi.patchPartLine.mock.calls[0][4].points as [
      number,
      number,
    ][];
    expect(movedPoints[0][0]).toBeGreaterThan(initialPoints[0][0]);

    // 2. Edit text on Segment 1 and blur to save.
    const row1 = screen.getByLabelText("Segment 1 text") as HTMLTextAreaElement;
    fireEvent.focus(row1);
    fireEvent.change(row1, { target: { value: "after text" } });
    fireEvent.blur(row1);

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "after text", previous_text: "before text" },
      );
    });

    // 3. First Cmd+Z undoes the text edit (not the move!).
    fireEvent.keyDown(window, { key: "z", metaKey: true });
    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "before text" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("before text"));
    expect(mockedApi.patchPartLine).toHaveBeenCalledTimes(1);

    // 4. Second Cmd+Z (even while row1 now holds focus!) undoes the line move!
    fireEvent.keyDown(row1, { key: "z", metaKey: true });
    await waitFor(() => {
      expect(mockedApi.patchPartLine).toHaveBeenCalledTimes(2);
    });
    expect(mockedApi.patchPartLine).toHaveBeenLastCalledWith(
      "project-1",
      "doc-1",
      "part-1",
      "line-1",
      { points: initialPoints },
    );

    // 5. Redo restores the move, then Redo restores the text!
    fireEvent.keyDown(row1, { key: "z", metaKey: true, shiftKey: true });
    await waitFor(() => {
      expect(mockedApi.patchPartLine).toHaveBeenCalledTimes(3);
    });
    expect(mockedApi.patchPartLine).toHaveBeenLastCalledWith(
      "project-1",
      "doc-1",
      "part-1",
      "line-1",
      { points: movedPoints },
    );

    fireEvent.keyDown(row1, { key: "z", metaKey: true, shiftKey: true });
    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "after text" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("after text"));
  });

  it("undoes a line reorder via Ctrl+Z and remaps ids after delete-undo", async () => {
    const a = line({ id: "line-a", order: 0 });
    const b = line({
      id: "line-b",
      order: 1,
      points: [
        [10, 60],
        [80, 60],
        [80, 90],
        [10, 90],
      ],
    });
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([a, b]);
    mockedApi.reorderPartLines.mockImplementation(async (_p, _d, _part, ids) =>
      ids.map((id, index) => ({
        ...(id === "line-a" ? a : b),
        order: index,
      })),
    );

    renderPageEditor();

    const row1 = await screen.findByLabelText("Segment 1 text");
    fireEvent.keyDown(row1, { key: "ArrowDown", altKey: true });

    await waitFor(() => {
      expect(mockedApi.reorderPartLines).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        ["line-b", "line-a"],
      );
    });

    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    await waitFor(() => {
      expect(mockedApi.reorderPartLines).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        ["line-a", "line-b"],
      );
    });
  });

  it("lets Cmd+Z immediately undo a freshly drawn region even when RegionLabelInput auto-focuses", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([line()]);
    mockedApi.createPartBlock.mockResolvedValue({
      id: "block-1",
      box: {
        points: [
          [0, 0],
          [100, 0],
          [100, 100],
          [0, 100],
        ],
      },
      label: null,
    });
    mockedApi.getPartLayout
      .mockResolvedValueOnce({ blocks: [], lines: [] })
      .mockResolvedValueOnce({
        blocks: [
          {
            id: "block-1",
            box: {
              points: [
                [0, 0],
                [100, 0],
                [100, 100],
                [0, 100],
              ],
            },
            label: null,
          },
        ],
        lines: [],
      })
      .mockResolvedValueOnce({ blocks: [], lines: [] });
    mockedApi.deletePartBlock.mockResolvedValue(undefined);

    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1/ });

    // Arm region tool (G) and draw a box on the canvas.
    fireEvent.keyDown(window, { key: "g" });
    const canvas = screen.getByRole("group", {
      name: /page geometry canvas/i,
    });
    canvas.getBoundingClientRect = () =>
      ({
        left: 0,
        top: 0,
        width: 640,
        height: 900,
        right: 640,
        bottom: 900,
        x: 0,
        y: 0,
        toJSON: () => {},
      }) as DOMRect;

    fireEvent.pointerDown(canvas, { clientX: 10, clientY: 10, button: 0 });
    fireEvent.pointerMove(canvas, { clientX: 110, clientY: 110, button: 0 });
    fireEvent.pointerUp(canvas, { clientX: 110, clientY: 110, button: 0 });

    const labelInput = await screen.findByLabelText("Region label");
    expect(document.activeElement).toBe(labelInput);

    // Pressing Cmd+Z while the empty auto-focused Region label input has focus
    // must immediately undo the region creation!
    fireEvent.keyDown(labelInput, { key: "z", metaKey: true });

    await waitFor(() => {
      expect(mockedApi.deletePartBlock).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        "block-1",
      );
    });
  });

  it("remaps segment ids after delete-undo so an earlier move on the same segment still undoes cleanly", async () => {
    const initialPoints: [number, number][] = [
      [10, 10],
      [60, 10],
      [60, 40],
      [10, 40],
    ];
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({ id: "line-old", order: 0, points: initialPoints }),
    ]);
    mockedApi.patchPartLine.mockImplementation(
      async (_p, _d, _part, lineId, payload) =>
        line({ id: lineId, order: 0, points: payload.points ?? initialPoints }),
    );
    mockedApi.deletePartLine.mockResolvedValue(undefined);
    mockedApi.createPartLine.mockImplementation(
      async (_p, _d, _part, payload) =>
        line({ id: "line-remapped", order: 0, points: payload.points }),
    );
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);

    try {
      renderPageEditor();
      const seg = await screen.findByRole("button", { name: /^Segment 1/ });

      // 1. Move segment.
      fireEvent.click(seg);
      fireEvent.keyDown(window, { key: "ArrowRight" });
      await waitFor(() =>
        expect(mockedApi.patchPartLine).toHaveBeenCalledTimes(1),
      );

      // 2. Delete segment.
      fireEvent.keyDown(window, { key: "Delete" });
      await waitFor(() =>
        expect(mockedApi.deletePartLine).toHaveBeenCalledWith(
          "project-1",
          "doc-1",
          "part-1",
          "line-old",
        ),
      );

      // 3. First Cmd+Z restores the deleted segment under a NEW server id.
      fireEvent.keyDown(window, { key: "z", metaKey: true });
      await waitFor(() =>
        expect(mockedApi.createPartLine).toHaveBeenCalledTimes(1),
      );

      // 4. Second Cmd+Z undoes the earlier move using the REMAPPED new id!
      fireEvent.keyDown(window, { key: "z", metaKey: true });
      await waitFor(() =>
        expect(mockedApi.patchPartLine).toHaveBeenLastCalledWith(
          "project-1",
          "doc-1",
          "part-1",
          "line-remapped",
          { points: initialPoints },
        ),
      );
    } finally {
      confirmSpy.mockRestore();
    }
  });

  it("waits for an in-flight text commit before executing an immediate Cmd+Z", async () => {
    let resolveCommit!: (value: {
      id: string;
      transcription_id: string;
      transcription_kind: "ground_truth";
      text: string;
      confidence: null;
      character_confidences: null;
    }) => void;
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        id: "line-1",
        order: 0,
        line_transcriptions: [
          {
            id: "tx-1",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "before",
            confidence: null,
            character_confidences: null,
          },
        ],
      }),
    ]);
    mockedApi.updateGroundTruthLineText
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveCommit = resolve;
          }),
      )
      .mockImplementationOnce(async (_p, _d, tid, lid, payload) => ({
        id: `tx-${lid}`,
        transcription_id: tid,
        transcription_kind: "ground_truth" as const,
        text: payload.text,
        confidence: null,
        character_confidences: null,
      }));

    renderPageEditor();
    const row1 = (await screen.findByLabelText(
      "Segment 1 text",
    )) as HTMLTextAreaElement;
    fireEvent.focus(row1);
    fireEvent.change(row1, { target: { value: "after" } });
    fireEvent.blur(row1);

    await waitFor(() =>
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenCalledTimes(1),
    );

    // Press Cmd+Z IMMEDIATELY while the first commit is still in flight!
    fireEvent.keyDown(window, { key: "z", metaKey: true });
    expect(mockedApi.updateGroundTruthLineText).toHaveBeenCalledTimes(1);

    // Resolve the in-flight commit -> queued Cmd+Z runs right after and reverts to "before"!
    resolveCommit({
      id: "tx-1",
      transcription_id: "ground-truth-1",
      transcription_kind: "ground_truth",
      text: "after",
      confidence: null,
      character_confidences: null,
    });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "before" },
      );
    });
    await waitFor(() => expect(row1.value).toBe("before"));
  });

  it("undoes an Approve on a model-seeded row (restoring the Approve button) and Redo re-approves it", async () => {
    const modelLine = line({
      id: "line-1",
      order: 0,
      line_transcriptions: [
        {
          id: "tx-model-1",
          transcription_id: "model-1",
          transcription_kind: "model",
          text: "model reading",
          confidence: 0.94,
          character_confidences: null,
        },
      ],
    });
    const approvedLine = line({
      id: "line-1",
      order: 0,
      line_transcriptions: [
        ...modelLine.line_transcriptions,
        {
          id: "tx-gt-1",
          transcription_id: "ground-truth-1",
          transcription_kind: "ground_truth",
          text: "model reading",
          confidence: null,
          character_confidences: null,
        },
      ],
    });
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listTranscriptions.mockResolvedValue([
      {
        id: "ground-truth-1",
        document_id: "doc-1",
        name: "Ground truth",
        kind: "ground_truth",
        created_by_job_id: null,
        created_at: "2026-06-16T10:00:00Z",
      },
      {
        id: "model-1",
        document_id: "doc-1",
        name: "Model layer",
        kind: "model",
        created_by_job_id: "job-1",
        created_at: "2026-06-16T10:01:00Z",
      },
    ]);
    mockedApi.listPartLines
      .mockResolvedValueOnce([modelLine])
      .mockResolvedValueOnce([approvedLine]);
    mockedApi.copyToGroundTruth.mockResolvedValue(undefined);
    mockedApi.updateGroundTruthLineText.mockImplementation(
      async (_p, _d, tid, lid, payload) => ({
        id: `tx-gt-${lid}`,
        transcription_id: tid,
        transcription_kind: "ground_truth" as const,
        text: payload.text,
        confidence: null,
        character_confidences: null,
      }),
    );

    renderPageEditor();

    const approveBtn = await screen.findByRole("button", {
      name: "Approve segment 1",
    });
    fireEvent.click(approveBtn);

    await waitFor(() => {
      expect(mockedApi.copyToGroundTruth).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "model-1",
        { line_ids: ["line-1"] },
      );
    });
    await waitFor(() => {
      expect(
        screen.queryByRole("button", { name: "Approve segment 1" }),
      ).toBeNull();
    });

    // Cmd+Z undoes the approval: server Ground truth clears and Approve button reappears.
    fireEvent.keyDown(window, { key: "z", metaKey: true });
    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "" },
      );
    });
    expect(
      await screen.findByRole("button", { name: "Approve segment 1" }),
    ).toBeInTheDocument();

    // Redo re-approves it: server Ground truth restored and Approve button disappears.
    fireEvent.keyDown(window, { key: "z", metaKey: true, shiftKey: true });
    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "model reading" },
      );
    });
    await waitFor(() => {
      expect(
        screen.queryByRole("button", { name: "Approve segment 1" }),
      ).toBeNull();
    });
  });
});
