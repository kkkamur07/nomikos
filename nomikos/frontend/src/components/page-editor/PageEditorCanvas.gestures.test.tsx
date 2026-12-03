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

/**
 * A left drag as a browser sends it: the pointer events, then the mouse
 * events the pan library listens for on the window. A cancelled pointerdown
 * sends no mouse events, as in a browser.
 */
function browserDrag(
  target: Element,
  from: [number, number],
  to: [number, number],
  init: { shiftKey?: boolean; button?: number; space?: boolean } = {},
) {
  const { space = false, button = 0, shiftKey } = init;
  const keys = shiftKey === undefined ? {} : { shiftKey };
  const start = { button, clientX: from[0], clientY: from[1], ...keys };
  const end = { button, clientX: to[0], clientY: to[1], ...keys };
  if (space) fireEvent.keyDown(window, { key: " ", code: "Space" });
  if (shiftKey) fireEvent.keyDown(window, { key: "Shift" });
  const mouse = fireEvent.pointerDown(target, start);
  if (mouse) fireEvent.mouseDown(target, start);
  fireEvent.pointerMove(canvas(), end);
  if (mouse) fireEvent.mouseMove(window, end);
  fireEvent.pointerUp(window, end);
  if (mouse) fireEvent.mouseUp(window, end);
  if (shiftKey) fireEvent.keyUp(window, { key: "Shift" });
  if (space) fireEvent.keyUp(window, { key: " ", code: "Space" });
}

/** Where the page was last moved to, or null if it never moved. */
function lastPan(onTransformed: ReturnType<typeof vi.fn>) {
  const calls = onTransformed.mock.calls;
  if (calls.length === 0) return null;
  const { positionX, positionY } = calls[calls.length - 1][0] as {
    positionX: number;
    positionY: number;
  };
  return [positionX, positionY];
}

function segmentShape(id: string): Element {
  const shape = canvas().querySelector(`[data-line-id="${id}"]`);
  if (!shape) throw new Error(`no segment ${id}`);
  return shape;
}

describe("PageEditorCanvas plain drag pans", () => {
  // Rewritten (#192 made it a rectangle that replaced the selection): a
  // plain drag on empty space pans again and selects nothing.
  it("a plain drag on empty space pans and selects nothing", () => {
    const onBoxSelectSegments = vi.fn();
    const onSelectSegment = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          onBoxSelectSegments,
          onSelectSegment,
          onTransformed,
        })}
      />,
    );

    browserDrag(canvas(), [95, 120], [75, 90]);

    expect(lastPan(onTransformed)).toEqual([-20, -30]);
    expect(onBoxSelectSegments).not.toHaveBeenCalled();
    expect(onSelectSegment).not.toHaveBeenCalled();
  });

  it("a plain drag on an unselected box pans and does not move it", () => {
    const onMoveSegments = vi.fn();
    const onSelectSegment = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          onMoveSegments,
          onSelectSegment,
          onTransformed,
        })}
      />,
    );

    browserDrag(segmentShape("C"), [50, 210], [60, 240]);
    fireEvent.click(segmentShape("C"));

    expect(lastPan(onTransformed)).toEqual([10, 30]);
    expect(onMoveSegments).not.toHaveBeenCalled();
    // The click that ends a pan is swallowed: releasing over C keeps A.
    expect(onSelectSegment).not.toHaveBeenCalled();
  });

  it("a plain drag on a selected box moves it and does not pan", () => {
    const onMoveSegments = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "C",
          onMoveSegments,
          onTransformed,
        })}
      />,
    );

    browserDrag(segmentShape("C"), [50, 210], [60, 240]);

    expect(onMoveSegments).toHaveBeenCalledWith(["C"], [10, 30]);
    expect(lastPan(onTransformed)).toBeNull();
  });

  it("Shift+drag over boxes adds them and does not pan", () => {
    const onBoxSelectSegments = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "C",
          onBoxSelectSegments,
          onTransformed,
        })}
      />,
    );

    // Starting on a box: Shift draws the rectangle from anywhere.
    browserDrag(segmentShape("A"), [50, 15], [60, 60], { shiftKey: true });

    expect(onBoxSelectSegments).toHaveBeenCalledWith(["A", "B"], true);
    expect(lastPan(onTransformed)).toBeNull();
  });

  it("at point level a plain drag on an unpicked point pans", () => {
    const onSegmentPointsChange = vi.fn();
    const onBoxSelectVertices = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [0],
          onSegmentPointsChange,
          onBoxSelectVertices,
          onTransformed,
        })}
      />,
    );
    const handle = screen.getByRole("button", { name: /^Segment vertex 2/ });

    browserDrag(handle, [90, 10], [70, 40]);

    expect(lastPan(onTransformed)).toEqual([-20, 30]);
    expect(onSegmentPointsChange).not.toHaveBeenCalled();
    expect(onBoxSelectVertices).not.toHaveBeenCalled();
  });

  it("at point level a plain drag on empty space pans", () => {
    const onBoxSelectVertices = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          onBoxSelectVertices,
          onTransformed,
        })}
      />,
    );

    browserDrag(canvas(), [80, 0], [95, 35]);

    expect(lastPan(onTransformed)).toEqual([15, 35]);
    expect(onBoxSelectVertices).not.toHaveBeenCalled();
  });

  it("at point level a plain drag on a picked point moves the picked points", () => {
    const onSegmentPointsChange = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [1, 2],
          onSegmentPointsChange,
          onTransformed,
        })}
      />,
    );
    const handle = screen.getByRole("button", { name: /^Segment vertex 2/ });

    // The handle drags once the pointer has travelled past its threshold.
    fireEvent.pointerDown(handle, { button: 0, clientX: 90, clientY: 10 });
    fireEvent.mouseDown(handle, { button: 0, clientX: 90, clientY: 10 });
    fireEvent.pointerMove(canvas(), { clientX: 95, clientY: 15 });
    fireEvent.pointerMove(canvas(), { clientX: 95, clientY: 15 });
    fireEvent.mouseMove(window, { clientX: 95, clientY: 15 });
    fireEvent.pointerUp(window);
    fireEvent.mouseUp(window);

    expect(onSegmentPointsChange).toHaveBeenCalledWith("A", [
      [10, 10],
      [95, 15],
      [95, 35],
      [10, 30],
    ]);
    expect(lastPan(onTransformed)).toBeNull();
  });

  it("at point level Shift+drag adds the points it catches and does not pan", () => {
    const onBoxSelectVertices = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [0],
          onBoxSelectVertices,
          onTransformed,
        })}
      />,
    );

    browserDrag(canvas(), [80, 0], [95, 35], { shiftKey: true });

    expect(onBoxSelectVertices).toHaveBeenCalledWith([1, 2], true);
    expect(lastPan(onTransformed)).toBeNull();
  });
});

describe("PageEditorCanvas Space and middle drag pan from a selected item", () => {
  function selectedBox() {
    const onMoveSegments = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "C",
          onMoveSegments,
          onTransformed,
        })}
      />,
    );
    return { onMoveSegments, onTransformed };
  }

  function pickedPoint() {
    const onSegmentPointsChange = vi.fn();
    const onTransformed = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({
          selectedSegmentId: "A",
          segmentVertexEditEnabled: true,
          selectedVertexIndices: [1, 2],
          onSegmentPointsChange,
          onTransformed,
        })}
      />,
    );
    const handle = screen.getByRole("button", { name: /^Segment vertex 2/ });
    return { handle, onSegmentPointsChange, onTransformed };
  }

  it("Space+drag on a selected box pans and does not move it", () => {
    const { onMoveSegments, onTransformed } = selectedBox();

    browserDrag(segmentShape("C"), [50, 210], [60, 240], { space: true });

    expect(lastPan(onTransformed)).toEqual([10, 30]);
    expect(onMoveSegments).not.toHaveBeenCalled();
  });

  it("a middle drag on a selected box pans and does not move it", () => {
    const { onMoveSegments, onTransformed } = selectedBox();

    browserDrag(segmentShape("C"), [50, 210], [60, 240], { button: 1 });

    expect(lastPan(onTransformed)).toEqual([10, 30]);
    expect(onMoveSegments).not.toHaveBeenCalled();
  });

  it("at point level Space+drag on a picked point pans and does not move it", () => {
    const { handle, onSegmentPointsChange, onTransformed } = pickedPoint();

    browserDrag(handle, [90, 10], [70, 40], { space: true });

    expect(lastPan(onTransformed)).toEqual([-20, 30]);
    expect(onSegmentPointsChange).not.toHaveBeenCalled();
  });

  it("at point level a middle drag on a picked point pans and does not move it", () => {
    const { handle, onSegmentPointsChange, onTransformed } = pickedPoint();

    browserDrag(handle, [90, 10], [70, 40], { button: 1 });

    expect(lastPan(onTransformed)).toEqual([-20, 30]);
    expect(onSegmentPointsChange).not.toHaveBeenCalled();
  });
});

describe("PageEditorCanvas selection rectangle", () => {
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

  // Rewritten (#192: a plain drag picked points and replaced them): only
  // Shift+drag picks the box's vertices, and it adds.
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

    drag([80, 0], [95, 35], { shiftKey: true });
    drag([0, 25], [15, 35], { shiftKey: true });

    expect(onBoxSelectVertices).toHaveBeenNthCalledWith(1, [1, 2], true);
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

  // Rewritten (#192: it selected C and moved it alone): the drag is the
  // pan library's, so the canvas neither selects nor moves.
  it("dragging an unselected segment neither selects nor moves it", () => {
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

    expect(onSelectSegment).not.toHaveBeenCalled();
    expect(onMoveSegments).not.toHaveBeenCalled();
  });

  // Rewritten (#192: Cmd+drag added C and moved both): Cmd+drag on an
  // unselected box pans like a plain drag; Cmd+click still adds it.
  it("a Cmd+drag on an unselected segment moves nothing", () => {
    const onMoveSegments = vi.fn();
    render(
      <PageEditorCanvas
        {...canvasProps({ selectedSegmentId: "A", onMoveSegments })}
      />,
    );

    drag([50, 210], [60, 210], { metaKey: true }, segmentShape("C"));

    expect(onMoveSegments).not.toHaveBeenCalled();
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

  // Rewritten (#192 settled it on the press): the press is the canvas's
  // Shift rectangle now, so the click that ends it drops the point.
  it("a Shift+click on a picked vertex drops it and moves nothing", () => {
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

    const handle = screen.getByRole("button", { name: /^Segment vertex 2/ });
    fireEvent.pointerDown(handle, { button: 0, shiftKey: true });
    fireEvent.pointerUp(window);
    fireEvent.click(handle, { shiftKey: true });

    expect(onSelectedVerticesChange).toHaveBeenCalledTimes(1);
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
