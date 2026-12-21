import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { ApiError } from "../../api/errors";
import {
  DOCUMENT,
  flushPageEditorEffects,
  line,
  mockedApi,
  renderPageEditor,
  resetPageEditorApiMocks,
} from "./testSupport";

describe("PageEditorPlaceholderPage transcription", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    resetPageEditorApiMocks();
  });

  afterEach(async () => {
    await flushPageEditorEffects();
    localStorage.clear();
  });

  it("pairs a selected Segment to imported text lines and updates Pairing progress", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line(),
      line({
        id: "line-2",
        order: 1,
        points: [
          [80, 20],
          [120, 20],
          [120, 50],
          [80, 50],
        ],
      }),
    ]);
    mockedApi.getPagePairing.mockResolvedValue({
      text_lines: [
        { order: 0, text: "alpha", paired_line_id: null },
        { order: 1, text: "beta", paired_line_id: null },
      ],
      pairing_progress: { paired_lines: 0, total_lines: 2, percent: 0 },
    });
    mockedApi.pairTextLine.mockResolvedValue({
      text_lines: [
        { order: 0, text: "alpha", paired_line_id: null },
        { order: 1, text: "beta", paired_line_id: "line-1" },
      ],
      pairing_progress: { paired_lines: 1, total_lines: 2, percent: 50 },
    });

    renderPageEditor();

    expect(
      await screen.findByText("Pairing progress: 0/2 Lines paired"),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Segment 1/ }));
    fireEvent.click(screen.getByRole("button", { name: /pair text line 2/i }));

    await waitFor(() => {
      expect(mockedApi.pairTextLine).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        { line_id: "line-1", text_line_order: 1 },
      );
    });
    expect(
      await screen.findByText("Pairing progress: 1/2 Lines paired"),
    ).toBeTruthy();
  });

  it("saves typed approved text in the Transcript pane and refreshes Pairing progress", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([line()]);
    mockedApi.getPagePairing
      .mockResolvedValueOnce({
        text_lines: [],
        pairing_progress: { paired_lines: 0, total_lines: 2, percent: 0 },
      })
      .mockResolvedValueOnce({
        text_lines: [],
        pairing_progress: { paired_lines: 1, total_lines: 2, percent: 50 },
      });
    mockedApi.updateGroundTruthLineText.mockResolvedValue({
      id: "line-tx-1",
      transcription_id: "ground-truth-1",
      transcription_kind: "ground_truth",
      text: "typed approved text",
      confidence: null,
      character_confidences: null,
    });

    renderPageEditor();

    const row = await screen.findByLabelText("Segment 1 text");
    fireEvent.focus(row);
    fireEvent.change(row, { target: { value: "typed approved text" } });
    fireEvent.keyDown(row, { key: "Enter" });

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        { text: "typed approved text", previous_text: "" },
      );
    });
    expect(
      await screen.findByText("Pairing progress: 1/2 Lines paired"),
    ).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Segment 1/ })).toHaveAttribute(
      "aria-current",
      "true",
    );
  });

  it("saves edited Ground truth text for a Segment in the Transcript pane", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        line_transcriptions: [
          {
            id: "line-tx-1",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "old approved text",
            confidence: null,
            character_confidences: null,
          },
          {
            id: "line-tx-2",
            transcription_id: "model-1",
            transcription_kind: "model",
            text: "model suggestion",
            confidence: 0.91,
            character_confidences: null,
          },
        ],
      }),
    ]);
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
        name: "Kraken run",
        kind: "model",
        created_by_job_id: "job-1",
        created_at: "2026-06-16T10:01:00Z",
      },
    ]);
    mockedApi.getPagePairing
      .mockResolvedValueOnce({
        text_lines: [],
        pairing_progress: { paired_lines: 1, total_lines: 1, percent: 100 },
      })
      .mockResolvedValueOnce({
        text_lines: [],
        pairing_progress: { paired_lines: 1, total_lines: 1, percent: 100 },
      });

    renderPageEditor();

    const textArea = await screen.findByLabelText("Segment 1 text");
    expect(textArea).toHaveValue("old approved text");
    fireEvent.change(textArea, { target: { value: "corrected ground truth" } });
    fireEvent.blur(textArea);

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        {
          text: "corrected ground truth",
          previous_text: "old approved text",
        },
      );
    });
  });

  it("re-runs OCR on the selected segment from the Transcript pane header", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listInferenceModels.mockResolvedValue([
      {
        id: "model-1",
        name: "kraken-transcribe-default",
        provider: "kraken",
        task: "transcribe",
        artifact_ref: "registry://greek-calamari-v1",
        default_params: {},
        created_at: "2026-06-16T10:00:00Z",
      },
    ]);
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
        created_by_job_id: "job-old",
        created_at: "2026-06-16T10:00:00Z",
      },
    ]);
    const groundTruthOnLine = {
      id: "line-tx-gt-1",
      transcription_id: "ground-truth-1",
      transcription_kind: "ground_truth" as const,
      text: "hand-checked text",
      confidence: null,
      character_confidences: null,
    };
    const oldModelOutput = {
      id: "line-tx-model-1",
      transcription_id: "model-1",
      transcription_kind: "model" as const,
      text: "old ocr",
      confidence: 0.8,
      character_confidences: null,
    };
    const freshModelOutput = {
      id: "line-tx-model-2",
      transcription_id: "model-2",
      transcription_kind: "model" as const,
      text: "fresh ocr",
      confidence: 0.92,
      character_confidences: null,
    };
    mockedApi.listPartLines.mockImplementation(async () => [
      line({
        line_transcriptions:
          mockedApi.getJob.mock.calls.length > 0
            ? [groundTruthOnLine, oldModelOutput, freshModelOutput]
            : [groundTruthOnLine, oldModelOutput],
      }),
    ]);
    mockedApi.enqueueTranscribePart.mockResolvedValue({
      job_id: "job-ocr-1",
      execution_target: "cloud",
      preferred_execution_target: "cloud",
      execution_target_substituted: false,
    });
    mockedApi.getJob.mockResolvedValue({
      id: "job-ocr-1",
      type: "transcribe",
      status: "done",
      payload: {},
      result: {
        transcription_id: "model-2",
        lines: [{ line_id: "line-1", text: "fresh ocr", confidence: 0.92 }],
      },
      error: null,
      document_id: "doc-1",
      document_part_id: "part-1",
      created_at: "2026-06-16T10:00:00Z",
      updated_at: "2026-06-16T10:00:00Z",
      started_at: "2026-06-16T10:00:00Z",
      completed_at: "2026-06-16T10:00:00Z",
    });

    renderPageEditor();
    fireEvent.click(await screen.findByRole("button", { name: /^Segment 1/ }));
    fireEvent.click(
      screen.getByRole("button", { name: /re-run ocr on segment 1/i }),
    );

    await waitFor(() => {
      expect(mockedApi.enqueueTranscribePart).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        { model_id: "model-1", line_ids: ["line-1"] },
      );
    });
    const jobsButton = await screen.findByRole("button", {
      name: /1 background job finished/i,
    });
    expect(jobsButton).toHaveTextContent("1 job finished");

    await waitFor(() => {
      expect(mockedApi.getJob).toHaveBeenCalledWith("job-ocr-1");
    });

    // Ground truth stays intact when OCR finishes.
    await waitFor(() => {
      expect(mockedApi.listPartLines.mock.calls.length).toBeGreaterThan(1);
    });
    expect(screen.getByLabelText("Segment 1 text")).toHaveValue(
      "hand-checked text",
    );
  });

  it("approves a model reading via the row Approve button", async () => {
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
        created_by_job_id: "job-old",
        created_at: "2026-06-16T10:01:00Z",
      },
    ]);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        line_transcriptions: [
          {
            id: "line-tx-model-1",
            transcription_id: "model-1",
            transcription_kind: "model",
            text: "model suggestion",
            confidence: 0.88,
            character_confidences: null,
          },
        ],
      }),
    ]);

    renderPageEditor();

    expect(await screen.findByLabelText("Segment 1 text")).toHaveValue(
      "model suggestion",
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Approve segment 1" }),
    );

    await waitFor(() => {
      expect(mockedApi.copyToGroundTruth).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "model-1",
        { line_ids: ["line-1"] },
      );
    });
  });

  it("saves a correction of the model output and keeps its link to it", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        line_transcriptions: [
          {
            id: "line-tx-model-1",
            transcription_id: "model-1",
            transcription_kind: "model",
            text: "model suggestion",
            confidence: 0.88,
            character_confidences: null,
          },
        ],
      }),
    ]);

    renderPageEditor();

    const row = await screen.findByLabelText("Segment 1 text");
    fireEvent.change(row, { target: { value: "my own reading" } });
    fireEvent.blur(row);

    await waitFor(() => {
      expect(mockedApi.updateGroundTruthLineText).toHaveBeenLastCalledWith(
        "project-1",
        "doc-1",
        "ground-truth-1",
        "line-1",
        {
          text: "my own reading",
          previous_text: "",
          seeded_from_transcription_id: "model-1",
        },
      );
    });
    expect(mockedApi.updateGroundTruthLineText).toHaveBeenCalledTimes(1);
    expect(mockedApi.copyToGroundTruth).not.toHaveBeenCalled();
  });

  it("approves with Ctrl+Enter and moves focus to the next row", async () => {
    const modelRow = (lineId: string, text: string) => ({
      id: `tx-${lineId}`,
      transcription_id: "model-1",
      transcription_kind: "model" as const,
      text,
      confidence: 0.88,
      character_confidences: null,
    });
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({ line_transcriptions: [modelRow("line-1", "first reading")] }),
      line({
        id: "line-2",
        order: 1,
        line_transcriptions: [modelRow("line-2", "second reading")],
      }),
    ]);

    renderPageEditor();

    const first = await screen.findByLabelText("Segment 1 text");
    expect(first).toHaveValue("first reading");
    first.focus();
    fireEvent.keyDown(first, { key: "Enter", ctrlKey: true });

    await waitFor(() => {
      expect(mockedApi.copyToGroundTruth).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "model-1",
        { line_ids: ["line-1"] },
      );
    });
    await waitFor(() => {
      expect(document.activeElement).toBe(
        screen.getByLabelText("Segment 2 text"),
      );
    });
    expect(mockedApi.updateGroundTruthLineText).not.toHaveBeenCalled();
  });

  it("approves all unapproved model readings with Approve all", async () => {
    const modelRow = (lineId: string, text: string) => ({
      id: `tx-${lineId}`,
      transcription_id: "model-1",
      transcription_kind: "model" as const,
      text,
      confidence: 0.88,
      character_confidences: null,
    });
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({ line_transcriptions: [modelRow("line-1", "first reading")] }),
      line({
        id: "line-2",
        order: 1,
        line_transcriptions: [modelRow("line-2", "second reading")],
      }),
    ]);

    renderPageEditor();

    fireEvent.click(
      await screen.findByRole("button", {
        name: "Approve all 2 model readings",
      }),
    );

    await waitFor(() => {
      expect(mockedApi.copyToGroundTruth).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "model-1",
        { line_ids: ["line-1", "line-2"] },
      );
    });
  });

  it("enforces RTL on empty rows when a Syriac HTR model is active", async () => {
    const syriacModel = {
      id: "model-syriac",
      name: "syriac-ppocr-v1",
      provider: "ppocr" as const,
      task: "transcribe" as const,
      artifact_ref: "registry://syriac-ppocr-v1",
      default_params: {},
      created_at: "2026-06-16T10:00:00Z",
    };
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listInferenceModels.mockResolvedValue([syriacModel]);
    mockedApi.resolvePartModelBinding.mockResolvedValue({
      binding: {
        id: "binding-syriac",
        task: "transcribe",
        model_id: "model-syriac",
        overrides: {},
      },
      model: syriacModel,
      effective_params: {},
    });
    mockedApi.listPartLines.mockResolvedValue([line()]);

    renderPageEditor();

    const row = (await screen.findByLabelText(
      "Segment 1 text",
    )) as HTMLTextAreaElement;
    await waitFor(() => {
      expect(row.getAttribute("dir")).toBe("rtl");
    });
    expect(row.getAttribute("data-script")).toBe("syriac");
    expect(row.style.direction).toBe("rtl");
    expect(row.style.unicodeBidi).toBe("embed");
    expect(row.style.textAlign).toBe("right");
  });

  it("surfaces Ground truth save API errors in the row and keeps the typed text visible", async () => {
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue([
      line({
        line_transcriptions: [
          {
            id: "line-tx-1",
            transcription_id: "ground-truth-1",
            transcription_kind: "ground_truth",
            text: "old approved text",
            confidence: null,
            character_confidences: null,
          },
        ],
      }),
    ]);
    mockedApi.updateGroundTruthLineText.mockRejectedValue(
      new ApiError("Only Ground truth transcriptions can be edited.", 400),
    );

    renderPageEditor();

    const textArea = await screen.findByLabelText("Segment 1 text");
    fireEvent.change(textArea, { target: { value: "typed but rejected" } });
    fireEvent.blur(textArea);

    expect(
      await screen.findByText(/Only Ground truth transcriptions can be edited/),
    ).toBeTruthy();
    expect(screen.getByLabelText("Segment 1 text")).toHaveValue(
      "typed but rejected",
    );
  });
});
