/**
 * The page's discovery aids: ``?`` opens the shortcut sheet, and a right-click
 * on the canvas opens the segment menu at the pointer.
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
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

const THREE = [segmentAt(0, 10), segmentAt(1, 40), segmentAt(2, 70)];

function segmentButton(number: number) {
  return screen.getByRole("button", {
    name: new RegExp(`^Segment ${number}(,|$)`),
  });
}

function menuItem(name: string) {
  return within(
    screen.getByRole("menu", { name: "Segment actions" }),
  ).getByRole("menuitem", { name: new RegExp(`^${name}`) });
}

describe("PageEditorPlaceholderPage shortcut sheet and context menu", () => {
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

  it("opens the shortcut sheet on ? and closes it on Esc", async () => {
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "?", shiftKey: true });
    expect(await screen.findByRole("dialog")).toBeTruthy();

    fireEvent.keyDown(document.activeElement ?? document.body, {
      key: "Escape",
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("keeps editor keys from the page while the sheet is open", async () => {
    // Delete asks first; say yes, so only the sheet can stop it.
    vi.spyOn(window, "confirm").mockReturnValue(true);
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
    fireEvent.click(segmentButton(1));
    const box = () =>
      screen.getByRole("button", { name: "Rectangle segment (B)" });

    fireEvent.keyDown(window, { key: "?", shiftKey: true });
    await screen.findByRole("dialog");
    const inSheet = document.activeElement ?? document.body;
    fireEvent.keyDown(inSheet, { key: "Delete" });
    await flushPageEditorEffects();
    fireEvent.keyDown(inSheet, { key: "b" });
    await flushPageEditorEffects();
    expect(mockedApi.deletePartLine).not.toHaveBeenCalled();
    expect(mockedApi.deletePartLines).not.toHaveBeenCalled();
    expect(box().getAttribute("aria-pressed")).toBe("false");

    fireEvent.keyDown(document.activeElement ?? document.body, {
      key: "Escape",
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    fireEvent.keyDown(window, { key: "b" });
    await waitFor(() =>
      expect(box().getAttribute("aria-pressed")).toBe("true"),
    );
  });

  it("puts an armed tool down before opening the menu", async () => {
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
    fireEvent.keyDown(window, { key: "b" });
    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Rectangle segment (B)" })
          .getAttribute("aria-pressed"),
      ).toBe("true"),
    );

    fireEvent.contextMenu(segmentButton(1), { clientX: 40, clientY: 40 });

    expect(
      await screen.findByRole("menu", { name: "Segment actions" }),
    ).toBeTruthy();
    expect(
      screen
        .getByRole("button", { name: "Select (V)" })
        .getAttribute("aria-pressed"),
    ).toBe("true");
  });

  it("selects an unselected box on right-click and opens the menu there", async () => {
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });

    fireEvent.contextMenu(segmentButton(2), { clientX: 120, clientY: 80 });

    expect(
      await screen.findByRole("menu", { name: "Segment actions" }),
    ).toBeTruthy();
    expect(segmentButton(2).getAttribute("aria-current")).toBe("true");
    expect(segmentButton(1).getAttribute("aria-current")).toBeNull();
    expect(menuItem("Split").hasAttribute("disabled")).toBe(false);
    expect(menuItem("Merge").hasAttribute("disabled")).toBe(true);
  });

  it("keeps a two-box selection on right-click and merges it from the menu", async () => {
    mockedApi.mergePartLines.mockResolvedValue([THREE[0], THREE[2]]);
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });
    fireEvent.click(segmentButton(1));
    fireEvent.click(segmentButton(2), { shiftKey: true });

    fireEvent.contextMenu(segmentButton(2), { clientX: 60, clientY: 60 });
    fireEvent.click(menuItem("Merge"));

    await waitFor(() => {
      expect(mockedApi.mergePartLines).toHaveBeenCalledWith(
        "project-1",
        "doc-1",
        "part-1",
        ["line-1", "line-2"],
      );
    });
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("enters point level from Edit points", async () => {
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });

    fireEvent.contextMenu(segmentButton(1), { clientX: 40, clientY: 40 });
    fireEvent.click(menuItem("Edit points"));

    expect(
      await screen.findByText(/click or Shift\+drag to select points/),
    ).toBeTruthy();
    expect(screen.queryByRole("menu")).toBeNull();

    fireEvent.contextMenu(segmentButton(1), { clientX: 40, clientY: 40 });
    expect(menuItem("Done editing points")).toBeTruthy();
  });

  // Approve copies the model reading into Ground truth: offered only where the
  // strip offers it, never over text a researcher already corrected.
  it("offers Approve only for an untouched model reading", async () => {
    const reading = (
      id: string,
      kind: "ground_truth" | "model",
      text: string,
    ) => ({
      id: `tx-${id}`,
      transcription_id: kind === "model" ? "model-1" : "ground-truth-1",
      transcription_kind: kind,
      text,
      confidence: null,
      character_confidences: null,
    });
    mockedApi.listPartLines.mockResolvedValue([
      {
        ...THREE[0],
        line_transcriptions: [
          reading("1", "ground_truth", "fixed"),
          reading("1m", "model", "guess"),
        ],
      },
      {
        ...THREE[1],
        line_transcriptions: [reading("2m", "model", "guess two")],
      },
      THREE[2],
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
    renderPageEditor();
    await screen.findByRole("button", { name: /^Segment 1(,|$)/ });

    fireEvent.contextMenu(segmentButton(1), { clientX: 40, clientY: 40 });
    await waitFor(() =>
      expect(menuItem("Approve").hasAttribute("disabled")).toBe(true),
    );
    fireEvent.keyDown(document.activeElement ?? document.body, {
      key: "Escape",
    });
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());

    fireEvent.contextMenu(segmentButton(2), { clientX: 40, clientY: 60 });
    await waitFor(() =>
      expect(menuItem("Approve").hasAttribute("disabled")).toBe(false),
    );
  });
});
