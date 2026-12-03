import { fireEvent, render, screen } from "@testing-library/react";
import type { ComponentProps } from "react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../api/client";
import { DEFAULT_PAGE_EDITOR_SETTINGS } from "./pageEditorSettings";

vi.mock("../AuthenticatedImage", () => ({
  AuthenticatedImage: ({ alt }: { alt: string }) => <img alt={alt} />,
}));

const { PageEditorCanvas } = await import("./PageEditorCanvas");

type CanvasProps = ComponentProps<typeof PageEditorCanvas>;

function segment(id: string, top: number): LineResponse {
  return {
    id,
    order: top,
    points: [
      [10, top],
      [90, top],
      [90, top + 20],
      [10, top + 20],
    ],
    baseline: [
      [10, top + 15],
      [90, top + 15],
    ],
    mask: null,
    line_transcriptions: [],
  } as unknown as LineResponse;
}

const noop = () => undefined;

function canvasProps(overrides: Partial<CanvasProps> = {}): CanvasProps {
  return {
    imageUrl: "blob:page",
    imageAlt: "page",
    imageWidth: 100,
    imageHeight: 300,
    layout: { blocks: [], lines: [] },
    lines: [segment("A", 10), segment("B", 50), segment("C", 200)],
    selectedSegmentId: null,
    selectedSegmentIds: [],
    pairedSegmentIds: new Set<string>(),
    mergeBusy: false,
    mergeError: null,
    onMergeSelected: noop,
    onClearMergeSelection: noop,
    drawingRectangle: false,
    drawingPolygon: false,
    draftStart: null,
    draftPolygon: [],
    settings: DEFAULT_PAGE_EDITOR_SETTINGS,
    segmentVertexEditEnabled: false,
    onSelectTool: noop,
    onPickDrawMode: noop,
    canDelete: false,
    onDeleteSelected: noop,
    onSelectedVerticesChange: noop,
    commitSignal: 0,
    onDraftStart: noop,
    onRectangleDrawn: noop,
    onPolygonPoint: noop,
    onPolygonComplete: noop,
    onSelectLine: noop,
    onSelectSegment: noop,
    onSegmentPointsChange: noop,
    ...overrides,
  };
}

function canvas(): SVGSVGElement {
  return screen.getByRole("group", {
    name: "Page geometry canvas",
  }) as unknown as SVGSVGElement;
}

// jsdom lays nothing out, so a pointer's client position is its page point.
function drag(
  from: [number, number],
  to: [number, number],
  init: { shiftKey?: boolean; metaKey?: boolean } = {},
  target: Element = canvas(),
) {
  fireEvent.pointerDown(target, {
    button: 0,
    clientX: from[0],
    clientY: from[1],
    ...init,
  });
  fireEvent.pointerMove(canvas(), { clientX: to[0], clientY: to[1], ...init });
  fireEvent.pointerUp(window, { clientX: to[0], clientY: to[1] });
}

function segmentShape(id: string): Element {
  const shape = canvas().querySelector(`[data-line-id="${id}"]`);
  if (!shape) throw new Error(`no segment ${id}`);
  return shape;
}

describe("PageEditorCanvas selection rectangle", () => {
  // Rewritten: a plain drag on empty space used to pan and only Shift+drag
  // boxed; now a plain drag is the rectangle and replaces the selection.
  it("a plain drag on empty space selects every segment it touches", () => {
    const onBoxSelectSegments = vi.fn();
    render(<PageEditorCanvas {...canvasProps({ onBoxSelectSegments })} />);

    drag([50, 0], [60, 60]);

    expect(onBoxSelectSegments).toHaveBeenCalledWith(["A", "B"], false);
  });

  it("Shift+drag adds to the selection", () => {
    const onBoxSelectSegments = vi.fn();
    render(<PageEditorCanvas {...canvasProps({ onBoxSelectSegments })} />);

    drag([50, 0], [60, 60], { shiftKey: true });

    expect(onBoxSelectSegments).toHaveBeenCalledWith(["A", "B"], true);
  });

  it("a press that does not travel leaves the click to the shapes", () => {
    const onBoxSelectSegments = vi.fn();
    render(<PageEditorCanvas {...canvasProps({ onBoxSelectSegments })} />);

    drag([50, 5], [51, 6], { shiftKey: true });

    expect(onBoxSelectSegments).not.toHaveBeenCalled();
  });

  it("an armed drawing tool keeps its own drag", () => {
    const onBoxSelectSegments = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({ onBoxSelectSegments, drawingPolygon: true })}
      />,
    );

    drag([50, 0], [60, 60]);

    expect(onBoxSelectSegments).not.toHaveBeenCalled();
  });

  // Rewritten: at point level (was: Shift+drag inside the selected segment)
  // any drag that does not start on a handle picks the box's vertices.
  it("at point level it picks vertices, not segments", () => {
    const onBoxSelectSegments = vi.fn();
    const onBoxSelectVertices = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          onBoxSelectSegments,
          onBoxSelectVertices,
        })}
      />,
    );

    drag([80, 0], [95, 35]);
    drag([0, 25], [15, 35], { shiftKey: true });

    expect(onBoxSelectVertices).toHaveBeenNthCalledWith(1, [1, 2], false);
    expect(onBoxSelectVertices).toHaveBeenNthCalledWith(2, [3], true);
    expect(onBoxSelectSegments).not.toHaveBeenCalled();
  });

  it("shows the point-level label only at point level", () => {
    const view = render(<PageEditorCanvas {...canvasProps()} />);
    expect(screen.queryByText("Editing points · Esc to exit")).toBeNull();

    view.rerender(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
        })}
      />,
    );
    expect(screen.getByText("Editing points · Esc to exit")).toBeTruthy();
  });
});

describe("PageEditorCanvas moving segments", () => {
  it("dragging a selected segment moves the whole selection", () => {
    const onMoveSegments = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "B",
          selectedSegmentIds: ["A", "B"],
          onMoveSegments,
        })}
      />,
    );

    drag([50, 60], [70, 90], {}, segmentShape("B"));

    expect(onMoveSegments).toHaveBeenCalledWith(["A", "B"], [20, 30]);
  });

  it("dragging an unselected segment selects it and moves it alone", () => {
    const onMoveSegments = vi.fn();
    const onSelectSegment = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          onMoveSegments,
          onSelectSegment,
        })}
      />,
    );

    drag([50, 210], [50, 230], {}, segmentShape("C"));

    expect(onSelectSegment).toHaveBeenCalledWith("C", false);
    expect(onMoveSegments).toHaveBeenCalledWith(["C"], [0, 20]);
  });

  it("a Cmd+drag on an unselected segment adds it and moves both", () => {
    const onMoveSegments = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({ selectedSegmentId: "A", onMoveSegments })}
      />,
    );

    drag([50, 210], [60, 210], { metaKey: true }, segmentShape("C"));

    expect(onMoveSegments).toHaveBeenCalledWith(["A", "C"], [10, 0]);
  });

  it("a press without travel moves nothing", () => {
    const onMoveSegments = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({ selectedSegmentId: "A", onMoveSegments })}
      />,
    );

    drag([50, 15], [51, 16], {}, segmentShape("A"));

    expect(onMoveSegments).not.toHaveBeenCalled();
  });
});

describe("PageEditorCanvas point level from the canvas", () => {
  it("double-click on a segment enters point level for it", () => {
    const onEnterPoints = vi.fn();
    render(<PageEditorCanvas {...canvasProps({ onEnterPoints })} />);

    fireEvent.doubleClick(segmentShape("B"));

    expect(onEnterPoints).toHaveBeenCalledWith("B");
  });

  it("at point level a click on another segment selects it", () => {
    const onSelectSegment = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          onSelectSegment,
        })}
      />,
    );

    fireEvent.click(segmentShape("B"), { shiftKey: true });

    expect(onSelectSegment).toHaveBeenCalledWith("B", false);
  });

  it("at point level a click on empty space clears the picked points", () => {
    const onSelectedVerticesChange = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [1],
          onSelectedVerticesChange,
        })}
      />,
    );

    fireEvent.click(canvas());

    expect(onSelectedVerticesChange).toHaveBeenCalledWith([]);
  });

  it("dragging a picked vertex moves every picked vertex", () => {
    const onSegmentPointsChange = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [1, 2],
          onSegmentPointsChange,
        })}
      />,
    );
    const handle = screen.getByRole("button", { name: /^Segment vertex 2/ });

    fireEvent.pointerDown(handle, { button: 0, clientX: 90, clientY: 10 });
    fireEvent.pointerMove(canvas(), { clientX: 95, clientY: 15 });
    fireEvent.pointerMove(canvas(), { clientX: 95, clientY: 15 });
    fireEvent.pointerUp(window);

    expect(onSegmentPointsChange).toHaveBeenCalledWith("A", [
      [10, 10],
      [95, 15],
      [95, 35],
      [10, 30],
    ]);
  });

  it("a Shift press on a picked vertex drops it and moves nothing", () => {
    const onSelectedVerticesChange = vi.fn();
    const onSegmentPointsChange = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [1, 2],
          onSelectedVerticesChange,
          onSegmentPointsChange,
        })}
      />,
    );

    fireEvent.pointerDown(
      screen.getByRole("button", { name: /^Segment vertex 2/ }),
      { button: 0, shiftKey: true },
    );
    fireEvent.pointerUp(window);

    expect(onSelectedVerticesChange).toHaveBeenCalledWith([2]);
    expect(onSegmentPointsChange).not.toHaveBeenCalled();
  });
});

describe("PageEditorCanvas cut tool", () => {
  it("sends the dragged line in page coordinates", () => {
    const onCutDrawn = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          drawingCut: true,
          canCut: true,
          onCutDrawn,
        })}
      />,
    );

    drag([50, 0], [52, 40]);

    expect(onCutDrawn).toHaveBeenCalledWith([
      [50, 0],
      [52, 40],
    ]);
  });

  it("Esc cancels the line before release", () => {
    const onCutDrawn = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          drawingCut: true,
          canCut: true,
          onCutDrawn,
        })}
      />,
    );

    fireEvent.pointerDown(canvas(), { button: 0, clientX: 50, clientY: 0 });
    fireEvent.pointerMove(canvas(), { clientX: 52, clientY: 40 });
    expect(screen.getByLabelText("Cut line")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.pointerUp(window, { clientX: 52, clientY: 40 });

    expect(onCutDrawn).not.toHaveBeenCalled();
    expect(screen.queryByLabelText("Cut line")).toBeNull();
  });

  it("does nothing without a segment to cut", () => {
    const onCutDrawn = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({ drawingCut: true, canCut: false, onCutDrawn })}
      />,
    );

    drag([50, 0], [52, 40]);

    expect(onCutDrawn).not.toHaveBeenCalled();
  });

  it("the island's Cut button is disabled until one segment is selected", () => {
    const view = render(<PageEditorCanvas {...canvasProps()} />);
    expect(
      (
        screen.getByRole("button", {
          name: "Cut segment in two (C)",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    view.rerender(
      <PageEditorCanvas
        {...canvasProps({ selectedSegmentId: "A", canCut: true })}
      />,
    );
    expect(
      (
        screen.getByRole("button", {
          name: "Cut segment in two (C)",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(false);
  });
});
