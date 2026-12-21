import { act, fireEvent, render, screen } from "@testing-library/react";
import { createRef, type ComponentProps, type ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import type { ReactZoomPanPinchRef } from "react-zoom-pan-pinch";

import type { LineResponse, PartLayoutResponse } from "../../api/client";
import {
  computeGentleFocusTransform,
  PageEditorCanvas,
} from "./PageEditorCanvas";
import { DEFAULT_PAGE_EDITOR_SETTINGS } from "./pageEditorSettings";

type TransformState = {
  scale: number;
  positionX: number;
  positionY: number;
};

const capture = vi.hoisted(() => ({
  instance: null as unknown,
  onTransformed: null as ((ref: unknown, state: TransformState) => void) | null,
}));

vi.mock("react-zoom-pan-pinch", async () => {
  const { useEffect } = await import("react");
  function TransformWrapper(props: {
    children: (helpers: { resetTransform: () => void }) => ReactNode;
    onTransformed?: (ref: unknown, state: TransformState) => void;
    ref?: ((instance: unknown) => void) | { current: unknown };
  }) {
    const { onTransformed, ref, children } = props;
    useEffect(() => {
      capture.onTransformed = onTransformed ?? null;
      if (typeof ref === "function") {
        ref(capture.instance);
      } else if (ref) {
        ref.current = capture.instance;
      }
    });
    return <>{children({ resetTransform: () => undefined })}</>;
  }
  function TransformComponent(props: { children?: ReactNode }) {
    return <div>{props.children}</div>;
  }
  return { TransformWrapper, TransformComponent };
});

vi.mock("../AuthenticatedImage", () => ({
  AuthenticatedImage: ({ alt }: { alt: string }) => <img alt={alt} />,
}));

function makeLine(
  id: string,
  order: number,
  pts: [number, number][],
): LineResponse {
  return { id, order, points: pts } as unknown as LineResponse;
}

function fakeViewport() {
  const setTransform = vi.fn();
  const viewport = {
    state: { scale: 1, positionX: 0, positionY: 0, previousScale: 1 },
    instance: {
      transformState: {
        scale: 1,
        positionX: 0,
        positionY: 0,
        previousScale: 1,
      },
      wrapperComponent: null,
    },
    setTransform,
  } as unknown as ReactZoomPanPinchRef;
  return { viewport, setTransform };
}

type CanvasProps = ComponentProps<typeof PageEditorCanvas>;

function baseProps(overrides: Partial<CanvasProps> = {}): CanvasProps {
  return {
    imageUrl: "/media/parts/part-1",
    imageAlt: "Page 0",
    imageWidth: 640,
    imageHeight: 900,
    layout: { blocks: [] } as unknown as PartLayoutResponse,
    lines: [
      makeLine("line-1", 0, [
        [10, 10],
        [50, 10],
        [50, 30],
        [10, 30],
      ]),
      makeLine("line-2", 1, [
        [60, 60],
        [120, 60],
        [120, 90],
        [60, 90],
      ]),
    ],
    selectedSegmentId: null,
    selectedSegmentIds: [],
    pairedSegmentIds: new Set<string>(),
    mergeBusy: false,
    mergeError: null,
    onMergeSelected: () => undefined,
    onClearMergeSelection: () => undefined,
    drawingRectangle: false,
    drawingPolygon: false,
    draftStart: null,
    draftPolygon: [],
    settings: DEFAULT_PAGE_EDITOR_SETTINGS,
    segmentVertexEditEnabled: false,
    onSelectTool: () => undefined,
    onPickDrawMode: () => undefined,
    canDelete: false,
    onDeleteSelected: () => undefined,
    selectedVertexIndex: null,
    onSelectedVertexChange: () => undefined,
    commitSignal: 0,
    onDraftStart: () => undefined,
    onRectangleDrawn: () => undefined,
    onPolygonPoint: () => undefined,
    onPolygonComplete: () => undefined,
    onSelectLine: () => undefined,
    onSelectSegment: () => undefined,
    onSegmentPointsChange: () => undefined,
    ...overrides,
  };
}

describe("PageEditorCanvas sync", () => {
  it("reports hover enter and leave per segment", () => {
    capture.instance = fakeViewport().viewport;
    const onHoverSegment = vi.fn();
    render(<PageEditorCanvas {...baseProps({ onHoverSegment })} />);

    const first = screen.getByRole("button", { name: /^Segment 1/ });
    fireEvent.mouseOver(first);
    expect(onHoverSegment).toHaveBeenCalledWith("line-1");
    fireEvent.mouseOut(first);
    expect(onHoverSegment).toHaveBeenCalledWith(null);
  });

  it("marks only the hovered segment", () => {
    capture.instance = fakeViewport().viewport;
    const view = render(
      <PageEditorCanvas {...baseProps({ hoveredSegmentId: "line-1" })} />,
    );

    expect(
      screen
        .getByRole("button", { name: /^Segment 1/ })
        .classList.contains("is-hovered"),
    ).toBe(true);
    expect(
      screen
        .getByRole("button", { name: /^Segment 2/ })
        .classList.contains("is-hovered"),
    ).toBe(false);

    view.rerender(
      <PageEditorCanvas {...baseProps({ hoveredSegmentId: "line-2" })} />,
    );
    expect(
      screen
        .getByRole("button", { name: /^Segment 1/ })
        .classList.contains("is-hovered"),
    ).toBe(false);
    expect(
      screen
        .getByRole("button", { name: /^Segment 2/ })
        .classList.contains("is-hovered"),
    ).toBe(true);
  });

  it("exposes the viewport and forwards transform state", () => {
    const { viewport } = fakeViewport();
    capture.instance = viewport;
    const viewportRef = createRef<ReactZoomPanPinchRef>();
    const onTransformed = vi.fn();
    render(<PageEditorCanvas {...baseProps({ viewportRef, onTransformed })} />);

    expect(viewportRef.current).toBe(viewport);
    act(() => {
      capture.onTransformed?.(viewport, {
        scale: 2,
        positionX: 5,
        positionY: 6,
      });
    });
    expect(onTransformed).toHaveBeenCalledWith({
      scale: 2,
      positionX: 5,
      positionY: 6,
    });
  });

  it("does not pan when the focused segment is already comfortably visible", () => {
    const { viewport, setTransform } = fakeViewport();
    capture.instance = viewport;
    const view = render(<PageEditorCanvas {...baseProps()} />);
    const host = view.container.querySelector(
      ".pe-canvas-host",
    ) as HTMLElement | null;
    if (!host) throw new Error("canvas host missing");
    Object.defineProperty(host, "clientWidth", {
      value: 640,
      configurable: true,
    });
    Object.defineProperty(host, "clientHeight", {
      value: 900,
      configurable: true,
    });

    // line-2 sits at [60..120, 60..90], already inside the 48px safe margin.
    view.rerender(
      <PageEditorCanvas
        {...baseProps({ focusRequest: { segmentId: "line-2", nonce: 1 } })}
      />,
    );
    expect(setTransform).not.toHaveBeenCalled();

    // Missing segment is also ignored.
    view.rerender(
      <PageEditorCanvas
        {...baseProps({ focusRequest: { segmentId: "missing", nonce: 2 } })}
      />,
    );
    expect(setTransform).not.toHaveBeenCalled();
  });

  it("gently pans only as far as needed when the focused segment is outside the safe margin", () => {
    const { viewport, setTransform } = fakeViewport();
    capture.instance = viewport;
    const offscreen = makeLine("line-off", 2, [
      [100, 1100],
      [300, 1100],
      [300, 1140],
      [100, 1140],
    ]);
    const props = baseProps({ lines: [...baseProps().lines, offscreen] });
    const view = render(<PageEditorCanvas {...props} />);
    const host = view.container.querySelector(
      ".pe-canvas-host",
    ) as HTMLElement | null;
    if (!host) throw new Error("canvas host missing");
    Object.defineProperty(host, "clientWidth", {
      value: 640,
      configurable: true,
    });
    Object.defineProperty(host, "clientHeight", {
      value: 900,
      configurable: true,
    });

    view.rerender(
      <PageEditorCanvas
        {...props}
        focusRequest={{ segmentId: "line-off", nonce: 1 }}
      />,
    );
    // Horizontal x=[100..300] is already within [48..592], so positionX stays 0.
    // Vertical safeBottom = 900 - 70 (island) - 48 (margin) = 782 -> 782 - 1140 = -358.
    expect(setTransform).toHaveBeenCalledTimes(1);
    expect(setTransform).toHaveBeenCalledWith(0, -358, 1, 200);
  });

  it("reads the live transform when the ref has no state key", () => {
    const setTransform = vi.fn();
    const viewport = {
      instance: {
        transformState: {
          scale: 2,
          positionX: 0,
          positionY: 0,
          previousScale: 2,
        },
        wrapperComponent: null,
      },
      setTransform,
    } as unknown as ReactZoomPanPinchRef;
    expect("state" in viewport).toBe(false);
    capture.instance = viewport;
    const view = render(<PageEditorCanvas {...baseProps()} />);
    const host = view.container.querySelector(
      ".pe-canvas-host",
    ) as HTMLElement | null;
    if (!host) throw new Error("canvas host missing");
    Object.defineProperty(host, "clientWidth", {
      value: 640,
      configurable: true,
    });
    Object.defineProperty(host, "clientHeight", {
      value: 900,
      configurable: true,
    });

    // line-1 is at [10..50, 10..30]; at scale 2 it renders at [20..100, 20..60],
    // which is inside the 48px top/left margin -> gentle nudge to (28, 28).
    view.rerender(
      <PageEditorCanvas
        {...baseProps({ focusRequest: { segmentId: "line-1", nonce: 1 } })}
      />,
    );
    expect(setTransform).toHaveBeenCalledTimes(1);
    expect(setTransform).toHaveBeenCalledWith(28, 28, 2, 200);
  });
});

describe("computeGentleFocusTransform", () => {
  it("returns null when the segment is already within the comfortable viewport", () => {
    const next = computeGentleFocusTransform(
      [
        [100, 100],
        [400, 100],
        [400, 150],
        [100, 150],
      ],
      { width: 640, height: 900 },
      { scale: 1, positionX: 0, positionY: 0 },
    );
    expect(next).toBeNull();
  });

  it("nudges a segment hidden behind the bottom island upward without moving X", () => {
    const next = computeGentleFocusTransform(
      [
        [120, 810],
        [420, 810],
        [420, 850],
        [120, 850],
      ],
      { width: 640, height: 900 },
      { scale: 1, positionX: 10, positionY: 0 },
    );
    expect(next).toEqual({ scale: 1, positionX: 10, positionY: -68 });
  });

  it("centers a segment wider than the viewport only when it does not span the safe area", () => {
    const next = computeGentleFocusTransform(
      [
        [0, 100],
        [1000, 100],
        [1000, 140],
        [0, 140],
      ],
      { width: 640, height: 900 },
      { scale: 1, positionX: 200, positionY: 0 },
    );
    expect(next).toEqual({ scale: 1, positionX: -180, positionY: 0 });
  });
});
