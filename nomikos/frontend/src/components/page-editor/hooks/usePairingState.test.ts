/**
 * What survives the deletion of the local-first OCR path (#60).
 *
 * The local run, its three abort causes, and the fallback from the helper to
 * the cloud were the loopback transport, and are deleted rather than rewritten.
 * The refusal rule was never about the transport: when no **inference host**
 * has **capacity** the platform answers 409 with a sentence the researcher can
 * act on, and it belongs on the page rather than in the generic error line.
 */
import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../../../api/errors";
import { queryClient, taggedMeta } from "../../../api/queryClient";
import { resourceTags } from "../../../api/resources";
import { platformNoCapacityMessage } from "../../../inference/platformMessages";
import { usePairingState } from "./usePairingState";
import type { api } from "../../../api/client";

const enqueueTranscribePart = vi.fn();
const listPartLines = vi.fn();
const listTranscriptions = vi.fn();
const getPagePairing = vi.fn();

vi.mock("../../../api/client", () => ({
  api: {
    enqueueTranscribePart: (
      ...args: Parameters<typeof api.enqueueTranscribePart>
    ) => enqueueTranscribePart(...args),
    listPartLines: (...args: Parameters<typeof api.listPartLines>) =>
      listPartLines(...args),
    listTranscriptions: (...args: Parameters<typeof api.listTranscriptions>) =>
      listTranscriptions(...args),
    getPagePairing: (...args: Parameters<typeof api.getPagePairing>) =>
      getPagePairing(...args),
  },
}));

const LINE = {
  id: "line-1",
  order: 0,
  kind: "rectangle",
  points: [
    [0, 0],
    [10, 0],
    [10, 10],
  ],
  source: "machine",
  manual_geometry: false,
  line_transcriptions: [],
};

/** The same segment once a researcher has approved text on it. */
const LINE_WITH_GROUND_TRUTH = {
  ...LINE,
  line_transcriptions: [
    {
      id: "line-tx-gt",
      transcription_id: "ground-truth-1",
      transcription_kind: "ground_truth",
      text: "hand-checked text",
      confidence: null,
    },
  ],
};

/** The Ground truth layer, as `listTranscriptions` still returns it. */
const GROUND_TRUTH_LAYER = {
  id: "ground-truth-1",
  created_by_job_id: null,
  kind: "ground_truth",
};

type SetupOptions = {
  lines?: (typeof LINE)[];
  selectedTranscriptionLayerId?: string | null;
  groundTruthTranscriptionId?: string | null;
};

function setup(options: SetupOptions = {}) {
  const setPairingError = vi.fn();
  const setSubmissionRefusal = vi.fn();
  const setSelectedTranscriptionLayerId = vi.fn();
  const trackJobAndWait = vi.fn().mockResolvedValue({
    status: "done",
    result: {
      transcription_id: "transcription-1",
      lines: [{ line_id: "line-1", text: "αβγ", confidence: 0.9 }],
    },
  });

  const view = renderHook(() =>
    usePairingState({
      projectId: "project-1",
      documentId: "document-1",
      partId: "part-1",
      lines: options.lines ?? [LINE],
      setLines: vi.fn(),
      transcriptionLayers: [],
      setTranscriptionLayers: vi.fn(),
      selectedTranscriptionLayerId:
        options.selectedTranscriptionLayerId ?? null,
      setSelectedTranscriptionLayerId,
      groundTruthTranscriptionId: options.groundTruthTranscriptionId ?? null,
      setTextLines: vi.fn(),
      setPairingProgress: vi.fn(),
      setPairingError,
      selectedTranscribeModelId: "model-1",
      setSubmissionRefusal,
      trackJobAndWait,
    }),
  );

  return {
    view,
    setPairingError,
    setSubmissionRefusal,
    setSelectedTranscriptionLayerId,
    trackJobAndWait,
  };
}

/**
 * A cached read of the published page, as `PublicDocumentPage` holds it. The
 * editor never renders it, which is why nothing here used to notice that a
 * transcription had just changed what a reader sees.
 */
const PUBLIC_DOCUMENT_KEY = ["public-document", "project-1", "document-1"];

async function seedPublishedPageRead() {
  await queryClient.fetchQuery({
    queryKey: PUBLIC_DOCUMENT_KEY,
    queryFn: () => Promise.resolve({ name: "before the run" }),
    meta: taggedMeta([resourceTags.publicDocument("project-1", "document-1")]),
  });
}

function publishedPageReadIsStale(): boolean {
  return queryClient.getQueryState(PUBLIC_DOCUMENT_KEY)?.isInvalidated ?? false;
}

describe("usePairingState OCR", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    enqueueTranscribePart.mockResolvedValue({ job_id: "cloud-job-1" });
    listPartLines.mockResolvedValue([LINE]);
    listTranscriptions.mockResolvedValue([GROUND_TRUTH_LAYER]);
    getPagePairing.mockResolvedValue({
      text_lines: [],
      pairing_progress: { paired_lines: 0, total_lines: 0, percent: 0 },
    });
  });

  it("explains a refused submission instead of reporting a generic failure", async () => {
    enqueueTranscribePart.mockRejectedValueOnce(
      new ApiError(platformNoCapacityMessage(), 409),
    );
    const { view, setPairingError, setSubmissionRefusal } = setup();

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(setSubmissionRefusal).toHaveBeenCalledWith(
      platformNoCapacityMessage(),
    );
    expect(setPairingError).not.toHaveBeenCalledWith(
      platformNoCapacityMessage(),
    );
  });

  it("makes the published page stale once a transcription lands", async () => {
    await seedPublishedPageRead();
    const { view } = setup();
    expect(publishedPageReadIsStale()).toBe(false);

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    // The reader's copy of this document now has different text in it.
    expect(publishedPageReadIsStale()).toBe(true);
  });

  it("leaves the published page alone when the submission is refused", async () => {
    enqueueTranscribePart.mockRejectedValueOnce(
      new ApiError(platformNoCapacityMessage(), 409),
    );
    await seedPublishedPageRead();
    const { view } = setup();

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    // Nothing was written, so nothing is stale.
    expect(publishedPageReadIsStale()).toBe(false);
  });

  it("stays quiet when the researcher cancels the job", async () => {
    enqueueTranscribePart.mockRejectedValueOnce(
      new DOMException("The operation was aborted.", "AbortError"),
    );
    const { view, setPairingError, setSubmissionRefusal } = setup();

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(setPairingError).not.toHaveBeenCalledWith(expect.any(String));
    expect(setSubmissionRefusal).not.toHaveBeenCalledWith(expect.any(String));
  });

  it("reports a job cancelled elsewhere as cancelled, not as a failure", async () => {
    const { view, trackJobAndWait, setPairingError } = setup();
    trackJobAndWait.mockResolvedValue({
      id: "cancelled-job-1",
      status: "cancelled",
      result: null,
    });
    listTranscriptions.mockResolvedValue([]);

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(setPairingError).not.toHaveBeenCalledWith(expect.any(String));
    expect(view.result.current.ocrMessage?.text).toBe("Job cancelled");
  });

  it("does not name a host in the message it reports", async () => {
    const { view } = setup();

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(view.result.current.ocrMessage?.text).not.toMatch(
      /\(local\)|locally|in the cloud/i,
    );
  });

  it("waits with a budget that outlasts a real cloud transcription", async () => {
    // The implicit 120s default was shorter than a cloud page run: the waiter
    // gave up on jobs that then finished, and the new layer only showed after
    // a page refresh.
    const { view, trackJobAndWait } = setup();

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    const options = trackJobAndWait.mock.calls[0]?.[2] as {
      timeoutMs?: number;
    };
    expect(options?.timeoutMs).toBeGreaterThan(120_000);
  });

  it("leaves Ground truth open and untouched when a segment run finishes", async () => {
    // The model output is a suggestion. Switching the dropdown to the new
    // model layer, and the draft box with it, read as "the model replaced my
    // Ground truth" even though the two layers are separate rows.
    listPartLines.mockResolvedValue([LINE_WITH_GROUND_TRUTH]);
    const { view, setSelectedTranscriptionLayerId } = setup({
      lines: [LINE_WITH_GROUND_TRUTH],
      selectedTranscriptionLayerId: "ground-truth-1",
      groundTruthTranscriptionId: "ground-truth-1",
    });

    act(() => {
      view.result.current.selectSegment("line-1");
    });
    await act(async () => {
      await view.result.current.runSegmentOcr();
    });

    expect(setSelectedTranscriptionLayerId).not.toHaveBeenCalledWith(
      "transcription-1",
    );
    expect(setSelectedTranscriptionLayerId).not.toHaveBeenCalled();
    expect(view.result.current.approvedTextDraft).toBe("hand-checked text");
  });

  it("opens Ground truth, not the model layer, when nothing is selected", async () => {
    listPartLines.mockResolvedValue([LINE_WITH_GROUND_TRUTH]);
    const { view, setSelectedTranscriptionLayerId } = setup({
      lines: [LINE_WITH_GROUND_TRUTH],
      selectedTranscriptionLayerId: null,
      groundTruthTranscriptionId: "ground-truth-1",
    });

    act(() => {
      view.result.current.selectSegment("line-1");
    });
    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(setSelectedTranscriptionLayerId).toHaveBeenCalledWith(
      "ground-truth-1",
    );
    expect(setSelectedTranscriptionLayerId).not.toHaveBeenCalledWith(
      "transcription-1",
    );
    expect(view.result.current.approvedTextDraft).toBe("hand-checked text");
  });

  it("opens Ground truth when the layer that was selected is gone", async () => {
    // The layer was deleted while the run was in flight. Keeping its id would
    // leave the selection resolving to no layer at all, which empties the
    // draft box over approved text the researcher never touched.
    listPartLines.mockResolvedValue([LINE_WITH_GROUND_TRUTH]);
    const { view, setSelectedTranscriptionLayerId } = setup({
      lines: [LINE_WITH_GROUND_TRUTH],
      selectedTranscriptionLayerId: "deleted-layer-1",
      groundTruthTranscriptionId: "ground-truth-1",
    });

    act(() => {
      view.result.current.selectSegment("line-1");
    });
    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(setSelectedTranscriptionLayerId).toHaveBeenCalledWith(
      "ground-truth-1",
    );
    expect(view.result.current.approvedTextDraft).toBe("hand-checked text");
  });

  it("reloads the layer the job created when the result is unreadable", async () => {
    const {
      view,
      trackJobAndWait,
      setPairingError,
      setSelectedTranscriptionLayerId,
    } = setup({
      selectedTranscriptionLayerId: "ground-truth-1",
      groundTruthTranscriptionId: "ground-truth-1",
    });
    trackJobAndWait.mockResolvedValueOnce({
      id: "cloud-job-1",
      status: "done",
      result: null,
    });
    listTranscriptions.mockResolvedValue([
      {
        id: "transcription-2",
        created_by_job_id: "cloud-job-1",
        kind: "model",
      },
    ]);

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    // The layer was committed before the job reported done, so the page must
    // reload it rather than refuse and strand the researcher on stale text.
    expect(listPartLines).toHaveBeenCalled();
    expect(setPairingError).not.toHaveBeenCalledWith(expect.any(String));
    expect(view.result.current.ocrMessage?.text).toMatch(/completed/i);
    // Reloading is not switching: the layer the job created is a suggestion
    // here too, so the open layer stays the researcher's.
    expect(setSelectedTranscriptionLayerId).not.toHaveBeenCalledWith(
      "transcription-2",
    );
  });

  it("switches to the new transcription layer after runRegionOcr completes", async () => {
    listPartLines.mockResolvedValue([LINE_WITH_GROUND_TRUTH]);
    listTranscriptions.mockResolvedValue([
      { id: "ground-truth-1", kind: "ground_truth", name: "Ground truth" },
      { id: "transcription-1", kind: "model", name: "Region model run" },
    ]);
    const { view, setSelectedTranscriptionLayerId } = setup({
      lines: [LINE_WITH_GROUND_TRUTH],
      selectedTranscriptionLayerId: "ground-truth-1",
      groundTruthTranscriptionId: "ground-truth-1",
    });

    await act(async () => {
      await view.result.current.runRegionOcr(
        "Marginal Note",
        ["line-1"],
        "coptic-v2",
      );
    });

    expect(enqueueTranscribePart).toHaveBeenCalledWith(
      "project-1",
      "document-1",
      "part-1",
      { model_id: "coptic-v2", line_ids: ["line-1"] },
    );
    expect(setSelectedTranscriptionLayerId).toHaveBeenLastCalledWith(
      "transcription-1",
    );
  });

  it("tracks and waits for every split job on a multi-model page before completing", async () => {
    const job1Entry = {
      job_id: "job-coptic",
      execution_target: "cloud" as const,
      preferred_execution_target: "cloud" as const,
      execution_target_substituted: false,
    };
    const job2Entry = {
      job_id: "job-syriac",
      execution_target: "cloud" as const,
      preferred_execution_target: "cloud" as const,
      execution_target_substituted: false,
    };
    enqueueTranscribePart.mockResolvedValueOnce({
      ...job1Entry,
      jobs: [job1Entry, job2Entry],
    });

    let resolveSecond!: (job: unknown) => void;
    const secondPromise = new Promise((resolve) => {
      resolveSecond = resolve;
    });

    const { view, trackJobAndWait } = setup();
    trackJobAndWait
      .mockResolvedValueOnce({
        id: "job-coptic",
        status: "done",
        result: {
          transcription_id: "layer-coptic",
          lines: [
            { line_id: "line-1", text: "coptic 1", confidence: 0.9 },
            { line_id: "line-2", text: "coptic 2", confidence: 0.9 },
          ],
        },
      })
      .mockReturnValueOnce(secondPromise);

    let runPromise!: Promise<void>;
    await act(async () => {
      runPromise = view.result.current.runPageOcr();
      await Promise.resolve();
    });

    // While the slower split job is still in flight, the run must not have
    // completed or refreshed with only the fast job's 2 segments.
    expect(view.result.current.ocrRunning).toBe(true);
    expect(view.result.current.ocrMessage).toBeNull();
    expect(trackJobAndWait).toHaveBeenCalledTimes(2);
    expect(trackJobAndWait.mock.calls[0]?.[0]).toEqual(job1Entry);
    expect(trackJobAndWait.mock.calls[0]?.[1]).toEqual({
      label: "Full page (1/2)",
      kind: "transcription-page",
    });
    expect(trackJobAndWait.mock.calls[1]?.[0]).toEqual(job2Entry);
    expect(trackJobAndWait.mock.calls[1]?.[1]).toEqual({
      label: "Full page (2/2)",
      kind: "transcription-page",
    });

    await act(async () => {
      resolveSecond({
        id: "job-syriac",
        status: "done",
        result: {
          transcription_id: "layer-syriac",
          lines: [
            { line_id: "line-3", text: "syriac 1", confidence: 0.95 },
            { line_id: "line-4", text: "syriac 2", confidence: 0.95 },
            { line_id: "line-5", text: "syriac 3", confidence: 0.95 },
          ],
        },
      });
      await runPromise;
    });

    expect(view.result.current.ocrRunning).toBe(false);
    expect(listPartLines).toHaveBeenCalledTimes(1);
    expect(view.result.current.ocrMessage?.text).toBe(
      "OCR prediction completed for 5 Segment(s).",
    );
  });

  it("refreshes completed split jobs even when a sibling split job fails", async () => {
    const job1Entry = {
      job_id: "job-ok",
      execution_target: "cloud" as const,
      preferred_execution_target: "cloud" as const,
      execution_target_substituted: false,
    };
    const job2Entry = {
      job_id: "job-fail",
      execution_target: "cloud" as const,
      preferred_execution_target: "cloud" as const,
      execution_target_substituted: false,
    };
    enqueueTranscribePart.mockResolvedValueOnce({
      ...job1Entry,
      jobs: [job1Entry, job2Entry],
    });

    const { view, trackJobAndWait, setPairingError } = setup();
    trackJobAndWait
      .mockResolvedValueOnce({
        id: "job-ok",
        status: "done",
        result: {
          transcription_id: "layer-ok",
          lines: [{ line_id: "line-1", text: "done line", confidence: 0.9 }],
        },
      })
      .mockRejectedValueOnce(new Error("unknown registry model id"));

    await act(async () => {
      await view.result.current.runPageOcr();
    });

    expect(listPartLines).toHaveBeenCalledTimes(1);
    expect(setPairingError).toHaveBeenCalledWith("unknown registry model id");
    expect(view.result.current.ocrRunning).toBe(false);
  });
});
