/**
 * Picking several Segments on the canvas and acting on the group: merge them
 * into one (the server joins their texts) or delete them in one request.
 */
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

function segmentAt(order: number, top: number) {
  return line({
    id: `line-${order + 1}`,
    order,
    points: [
      [10, top],
      [50, top],
      [50, top + 20],
      [10, top + 20],
    ],
  });
}

function withGroundTruth(segment: ReturnType<typeof line>, text: string) {
  return {
    ...segment,
    line_transcriptions: [
      {
        id: `lt-${segment.id}`,
        transcription_id: "ground-truth-1",
        transcription_kind: "ground_truth",
        text,
        confidence: null,
      },
    ],
  };
}

const THREE = [segmentAt(0, 10), segmentAt(1, 40), segmentAt(2, 70)];

/** ``Segment 1`` alone, or with the ", paired" / ", selected for merge" tail. */
function segmentButton(number: number) {
  return screen.getByRole("button", {
    name: new RegExp(`^Segment ${number}(,|$)`),
  });
}

async function selectTwoSegments() {
  await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
  fireEvent.click(segmentButton(1));
  fireEvent.click(segmentButton(2), { shiftKey: true });
}

describe("PageEditorPlaceholderPage merge", () => {
  beforeEach(() => {
    resetPageEditorApiMocks();
    mockedApi.getDocument.mockResolvedValue(DOCUMENT);
    mockedApi.listPartLines.mockResolvedValue(THREE);
  });

  afterEach(async () => {
    localStorage.removeItem("nomikos_page_editor_settings");
    vi.restoreAllMocks();
    await flushPageEditorEffects();
  });

  it("shows no merge action until a second Segment is shift-clicked", async () => {
    renderPageEditor();

    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
    fireEvent.click(segmentButton(1));
    expect(screen.queryByRole("button", { name: /^Merge \(/ })).toBeNull();

    fireEvent.click(segmentButton(2), { shiftKey: true });

    expect(
      await screen.findByRole("button", { name: "Merge (2)" }),
    ).toBeTruthy();
  });

  it("shift-clicking a chosen Segment again takes it back out of the group", async () => {
    renderPageEditor();
    await selectTwoSegments();
    expect(
      await screen.findByRole("button", { name: "Merge (2)" }),
    ).toBeTruthy();

    fireEvent.click(segmentButton(2), { shiftKey: true });

    await waitFor(() => {
      expect(screen.queryByRole("button", { name: /^Merge \(/ })).toBeNull();
    });
  });

  it("merges the group in page order and replaces the canvas with the answer", async () => {
    mockedApi.mergePartLines.mockResolvedValue([THREE[0], THREE[2]]);
    renderPageEditor();
    await selectTwoSegments();

    fireEvent.click(await screen.findByRole("button", { name: "Merge (2)" }));

    await waitFor(() => {
      expect(mockedApi.mergePartLines).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        ["line-1", "line-2"],
      );
    });
    expect(await screen.findByText("2 Segments")).toBeTruthy();
  });

  it("shows the text the server kept, not the last clicked Segment's", async () => {
    // Segment 1 carries "alpha"; the shift-click on blank Segment 2 loads an
    // empty draft, and the server keeps Segment 1. Saving that empty draft
    // would wipe the text the merge preserved.
    // The strip only opens with the transcript column off.
    localStorage.setItem(
      "nomikos_page_editor_settings",
      JSON.stringify({ sideBySide: false }),
    );
    const alpha = withGroundTruth(THREE[0], "alpha");
    mockedApi.listPartLines.mockResolvedValue([alpha, THREE[1], THREE[2]]);
    mockedApi.mergePartLines.mockResolvedValue([alpha, THREE[2]]);
    renderPageEditor();
    await selectTwoSegments();

    fireEvent.click(await screen.findByRole("button", { name: "Merge (2)" }));

    await waitFor(() => {
      expect(
        screen.getByRole("textbox", { name: /text for selected Segment/ }),
      ).toHaveValue("alpha");
    });
  });

  it("merges from the keyboard with M", async () => {
    mockedApi.mergePartLines.mockResolvedValue([THREE[0], THREE[2]]);
    renderPageEditor();
    await selectTwoSegments();
    await screen.findByRole("button", { name: "Merge (2)" });

    fireEvent.keyDown(window, { key: "m" });

    await waitFor(() => {
      expect(mockedApi.mergePartLines).toHaveBeenCalled();
    });
  });

  it("deletes the whole group with one request on Delete", async () => {
    mockedApi.deletePartLines.mockResolvedValue([THREE[2]]);
    const confirm = vi.spyOn(window, "confirm");
    renderPageEditor();
    await selectTwoSegments();
    await screen.findByRole("button", { name: "Merge (2)" });

    fireEvent.keyDown(window, { key: "Delete" });

    await waitFor(() => {
      expect(mockedApi.deletePartLines).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        ["line-1", "line-2"],
      );
    });
    expect(mockedApi.deletePartLine).not.toHaveBeenCalled();
    expect(confirm).not.toHaveBeenCalled();
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: /^Merge \(/ })).toBeNull();
    });
  });

  it("saves an undo point first and offers Undo, which restores it", async () => {
    mockedApi.deletePartLines.mockResolvedValue([THREE[2]]);
    mockedApi.restorePartHistorySnapshot.mockResolvedValue(THREE);
    renderPageEditor();
    await selectTwoSegments();
    await screen.findByRole("button", { name: "Merge (2)" });

    fireEvent.keyDown(window, { key: "Delete" });

    await screen.findByText("Deleted 2 segments.");
    expect(
      mockedApi.createPartHistorySnapshot.mock.invocationCallOrder[0],
    ).toBeLessThan(mockedApi.deletePartLines.mock.invocationCallOrder[0]);

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(mockedApi.restorePartHistorySnapshot).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        "snapshot-1",
      );
    });
    await waitFor(() => {
      expect(screen.queryByText("Deleted 2 segments.")).toBeNull();
    });
  });

  it("Cmd+Z takes the Undo offer while it shows", async () => {
    mockedApi.mergePartLines.mockResolvedValue([THREE[0], THREE[2]]);
    mockedApi.restorePartHistorySnapshot.mockResolvedValue(THREE);
    renderPageEditor();
    await selectTwoSegments();
    fireEvent.click(await screen.findByRole("button", { name: "Merge (2)" }));
    await screen.findByText("Merged 2 segments.");

    fireEvent.keyDown(window, { key: "z", metaKey: true });

    await waitFor(() => {
      expect(mockedApi.restorePartHistorySnapshot).toHaveBeenCalledTimes(1);
    });
  });

  it("writes nothing when the undo point cannot be saved", async () => {
    mockedApi.createPartHistorySnapshot.mockRejectedValue(new Error("down"));
    renderPageEditor();
    await selectTwoSegments();
    await screen.findByRole("button", { name: "Merge (2)" });

    fireEvent.keyDown(window, { key: "Delete" });

    await screen.findByText(/Could not save an undo point/);
    expect(mockedApi.deletePartLines).not.toHaveBeenCalled();
  });
});
