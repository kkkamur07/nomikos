import { useEffect, useRef, useState, type Ref, type RefObject } from "react";
import {
  TransformComponent,
  TransformWrapper,
  type ReactZoomPanPinchContentRef,
  type ReactZoomPanPinchRef,
} from "react-zoom-pan-pinch";
import type { LinePoint } from "../../api/client";
import { resetPanVelocityTracking } from "../../utils/zoomPanVelocity";
import { useZoomLayerHint } from "../../utils/zoomLayerHint";
import { CanvasSurface, type CanvasSurfaceProps } from "./CanvasSurface";
import { normalizeGeometryPoints } from "./canvasGeometry";
import { fitTransform } from "./canvasZoom";
import {
  PageEditorCanvasIsland,
  type DrawTool,
} from "./PageEditorCanvasIsland";
import { PageEditorMergeBar } from "./PageEditorMergeBar";
import { useCanvasDragGesture } from "./useCanvasDragGesture";
import { useSmoothWheelZoom } from "./useSmoothWheelZoom";
import { useShiftHeld } from "./useShiftHeld";
import { PRESS_TAKEN_CLASS } from "./pressTaken";
import { useSpacePan } from "./useSpacePan";
import { useStableCallback } from "./useStableCallback";
import { useVertexEdit } from "./useVertexEdit";

const ZOOM_ANIMATION_MS = 220;
const ZOOM_BUTTON_STEP = 0.12;
const MIN_SCALE = 0.15;
const MAX_SCALE = 8;
/**
 * The island is 40px tall and sits 14px off the bottom edge. Fitting has to
 * treat that strip as gone, or a fitted page parks its final lines behind it.
 */
const ISLAND_RESERVED_PX = 70;
const FIT_PADDING_PX = 24;
/** A press that travels this far (screen px) is a pan, not a click. */
const PAN_CLICK_THRESHOLD_PX = 4;
const NO_VERTICES: readonly number[] = [];
const NO_IDS: readonly string[] = [];
/** Animation for a programmatic "bring this segment into view" request. */
const FOCUS_ANIMATION_MS = 200;
/** Comfortable inset kept around a focused segment when panning it into view. */
const FOCUS_MARGIN_PX = 48;
/** Ignore sub-pixel deltas so already-visible segments never trigger a pan. */
const FOCUS_EPSILON_PX = 0.5;

export type ViewportTransform = {
  scale: number;
  positionX: number;
  positionY: number;
};

/**
 * The typings claim the ref carries `state`, but at runtime it is undefined.
 * The live transform lives at `instance.transformState`.
 */
function currentTransform(viewport: ReactZoomPanPinchRef): ViewportTransform {
  const live = viewport as unknown as {
    instance?: {
      transformState?: {
        scale?: number;
        positionX?: number;
        positionY?: number;
      };
    };
    state?: {
      scale?: number;
      positionX?: number;
      positionY?: number;
    };
  };
  const ts = live.instance?.transformState ?? live.state;
  return {
    scale: ts?.scale ?? 1,
    positionX: ts?.positionX ?? 0,
    positionY: ts?.positionY ?? 0,
  };
}

/**
 * Compute the minimal pan needed to bring ``segmentPoints`` comfortably inside
 * the visible viewport at the current scale, or ``null`` when the segment is
 * already visible (so selecting a visible line never jumps the canvas).
 */
export function computeGentleFocusTransform(
  segmentPoints: readonly LinePoint[],
  viewportSize: { width: number; height: number },
  current: ViewportTransform,
): ViewportTransform | null {
  if (segmentPoints.length === 0) return null;
  const { width: viewWidth, height: viewHeight } = viewportSize;
  if (viewWidth <= 0 || viewHeight <= 0) return null;

  const { scale, positionX, positionY } = current;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [x, y] of segmentPoints) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const usableHeight = Math.max(0, viewHeight - ISLAND_RESERVED_PX);
  const marginX = Math.min(FOCUS_MARGIN_PX, viewWidth * 0.15);
  const marginY = Math.min(FOCUS_MARGIN_PX, usableHeight * 0.15);

  const safeLeft = marginX;
  const safeRight = viewWidth - marginX;
  const safeTop = marginY;
  const safeBottom = Math.max(safeTop, usableHeight - marginY);

  const segLeft = positionX + minX * scale;
  const segRight = positionX + maxX * scale;
  const segTop = positionY + minY * scale;
  const segBottom = positionY + maxY * scale;

  const safeWidth = safeRight - safeLeft;
  const safeHeight = safeBottom - safeTop;
  const segWidth = segRight - segLeft;
  const segHeight = segBottom - segTop;

  let nextX = positionX;
  if (segWidth > safeWidth) {
    if (segLeft > safeLeft || segRight < safeRight) {
      const centerX = (minX + maxX) / 2;
      nextX = viewWidth / 2 - centerX * scale;
    }
  } else if (segLeft < safeLeft) {
    nextX = safeLeft - minX * scale;
  } else if (segRight > safeRight) {
    nextX = safeRight - maxX * scale;
  }

  let nextY = positionY;
  if (segHeight > safeHeight) {
    if (segTop > safeTop || segBottom < safeBottom) {
      const centerY = (minY + maxY) / 2;
      nextY = (safeTop + safeBottom) / 2 - centerY * scale;
    }
  } else if (segTop < safeTop) {
    nextY = safeTop - minY * scale;
  } else if (segBottom > safeBottom) {
    nextY = safeBottom - maxY * scale;
  }

  if (
    Math.abs(nextX - positionX) < FOCUS_EPSILON_PX &&
    Math.abs(nextY - positionY) < FOCUS_EPSILON_PX
  ) {
    return null;
  }

  return { scale, positionX: nextX, positionY: nextY };
}

/** Write through to an optional forwarded ref without disturbing the local one. */
function assignRef<T>(ref: Ref<T> | undefined, value: T): void {
  if (!ref) return;
  if (typeof ref === "function") {
    ref(value);
  } else {
    (ref as RefObject<T | null>).current = value;
  }
}

type PageEditorCanvasProps = Omit<
  CanvasSurfaceProps,
  | "draftEnd"
  | "onDraftMove"
  | "zoomLevel"
  | "suppressBaselineSegmentId"
  | "vertexEditPoints"
  | "draggedVertexIndex"
  | "pendingVertexIndex"
  | "onVertexPointerDown"
  | "onVertexClick"
  | "onVertexPointerMove"
  | "onInsertVertexOnEdge"
  | "draftPolygonCursor"
  | "onDraftPolygonCursor"
  | "onSelectVertex"
  | "selectedVertexIndices"
  | "panOverride"
  | "dragGesture"
  | "onDragStart"
  | "onDragMove"
> & {
  /** Tool controls for the on-canvas island. */
  onSelectTool: () => void;
  onPickDrawMode: (mode: DrawTool) => void;
  /**
   * A right-click on the canvas, at the pointer in viewport pixels, with the
   * box under it (null on empty space).
   */
  onContextMenuAt?: (x: number, y: number, lineId: string | null) => void;
  /** The Region tool is armed: the rectangle drag draws a region, not a Segment. */
  drawingRegion?: boolean;
  /** Exactly one segment is selected, so the Cut tool has something to cut. */
  canCut?: boolean;
  /** A cut line dragged across the selected segment, in page coordinates. */
  onCutDrawn?: (points: [LinePoint, LinePoint]) => void;
  /** A Shift+drag rectangle over boxes: every one it touched. */
  onBoxSelectSegments?: (lineIds: string[], additive: boolean) => void;
  /** A Shift+drag rectangle at point level: the vertices it caught. */
  onBoxSelectVertices?: (indices: number[], additive: boolean) => void;
  /** Boxes dragged together, by an offset in page coordinates. */
  onMoveSegments?: (lineIds: string[], delta: LinePoint) => void;
  canDelete: boolean;
  onDeleteSelected: () => void;
  /** Merge bar, shown only while two or more segments are picked. */
  mergeBusy: boolean;
  mergeError: string | null;
  onMergeSelected: () => void;
  onClearMergeSelection: () => void;
  /** The picked vertices at point level. */
  selectedVertexIndices?: readonly number[];
  onSelectedVerticesChange: (indices: number[]) => void;
  commitSignal: number;
  onSegmentPointsChange: (
    segmentId: string,
    points: LinePoint[],
  ) => void | Promise<void>;
  /** Exposes the internal zoom/pan viewport so a sibling pane can link to it. */
  viewportRef?: Ref<ReactZoomPanPinchRef>;
  /** Reports zoom/pan state after every transform, for linked viewports. */
  onTransformed?: (state: {
    scale: number;
    positionX: number;
    positionY: number;
  }) => void;
  /** Bring this segment into view. Handled once per nonce, then ignored. */
  focusRequest?: { segmentId: string; nonce: number } | null;
};

export function PageEditorCanvas(props: PageEditorCanvasProps) {
  const {
    imageUrl,
    imageWidth,
    imageHeight,
    lines,
    selectedSegmentId,
    drawingRectangle: drawingSegmentRectangle,
    drawingRegion = false,
    drawingPolygon,
    drawingCut = false,
    settings,
    segmentVertexEditEnabled,
    viewportRef,
    onTransformed,
    focusRequest,
  } = props;
  // The Region tool draws with the same drag as a rectangle Segment; only
  // what the page does with the finished rectangle differs.
  const drawingRectangle = drawingSegmentRectangle || drawingRegion;
  const [zoomLevel, setZoomLevel] = useState(1);
  const spaceHeld = useSpacePan();
  const shiftHeld = useShiftHeld();
  const { transforming, markTransforming } = useZoomLayerHint();
  const [draftEnd, setDraftEnd] = useState<LinePoint | null>(null);
  const [draftPolygonCursor, setDraftPolygonCursor] =
    useState<LinePoint | null>(null);
  const transformRef = useRef<ReactZoomPanPinchRef>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const panStartRef = useRef<{ x: number; y: number } | null>(null);
  const panMovedRef = useRef(false);
  const canvasWidth = imageWidth;
  const canvasHeight = imageHeight;
  const isDrawing = drawingRectangle || drawingPolygon || drawingCut;
  const vertex = useVertexEdit({
    lines,
    selectedSegmentId,
    segmentVertexEditEnabled,
    selectedVertexIndices: props.selectedVertexIndices ?? NO_VERTICES,
    zoomLevel,
    commitSignal: props.commitSignal,
    onSelectedVerticesChange: props.onSelectedVerticesChange,
    onSegmentPointsChange: props.onSegmentPointsChange,
  });

  const selectToolActive = !isDrawing;
  const drag = useCanvasDragGesture({
    zoomLevel,
    panOverride: spaceHeld,
    selectToolActive,
    drawingCut,
    cutSegmentId: props.canCut ? selectedSegmentId : null,
    vertexBoxPoints: segmentVertexEditEnabled ? vertex.vertexEditPoints : null,
    selectedIds:
      props.selectedSegmentIds.length > 0
        ? props.selectedSegmentIds
        : selectedSegmentId
          ? [selectedSegmentId]
          : NO_IDS,
    lines,
    onCut: (points) => props.onCutDrawn?.(points),
    // Only Shift draws a rectangle, and a Shift rectangle always adds.
    onBoxSegments: (ids) => props.onBoxSelectSegments?.(ids, true),
    onBoxVertices: (indices) => props.onBoxSelectVertices?.(indices, true),
    onMoveSegments: (ids, delta) => props.onMoveSegments?.(ids, delta),
  });

  // The memoised surface only skips a render when every callback it gets
  // keeps its identity, whatever the parent hands in.
  const onDraftStart = useStableCallback((point: LinePoint) => {
    setDraftEnd(point);
    props.onDraftStart(point);
  });
  const onRectangleDrawn = useStableCallback((point: LinePoint) => {
    props.onRectangleDrawn(point);
    setDraftEnd(null);
  });
  const onPolygonPoint = useStableCallback(props.onPolygonPoint);
  const onPolygonComplete = useStableCallback(props.onPolygonComplete);
  const onSelectLine = useStableCallback(props.onSelectLine);
  const onSelectSegment = useStableCallback(props.onSelectSegment);
  const onEnterPoints = useStableCallback((lineId: string) =>
    props.onEnterPoints?.(lineId),
  );
  const onHoverSegment = useStableCallback((lineId: string | null) =>
    props.onHoverSegment?.(lineId),
  );
  const onSelectRegion = useStableCallback((regionId: string) =>
    props.onSelectRegion?.(regionId),
  );

  useEffect(() => {
    if (!drawingRectangle) setDraftEnd(null);
  }, [drawingRectangle]);

  useEffect(() => {
    if (!drawingPolygon) setDraftPolygonCursor(null);
  }, [drawingPolygon]);

  useSmoothWheelZoom(hostRef, transformRef, {
    minScale: MIN_SCALE,
    maxScale: MAX_SCALE,
    speed: settings.wheelZoomSpeed,
  });

  const zoomAnimated = (direction: "in" | "out") => {
    const ref = transformRef.current;
    if (!ref) return;
    if (direction === "in") ref.zoomIn(ZOOM_BUTTON_STEP, ZOOM_ANIMATION_MS);
    else ref.zoomOut(ZOOM_BUTTON_STEP, ZOOM_ANIMATION_MS);
  };

  /**
   * Fit the whole folio into the visible canvas.
   *
   * centerView only re-centres at the current scale, which is not what a
   * button called "Fit page to view" promises.
   */
  const fitToView = () => {
    const ref = transformRef.current;
    const wrapper = ref?.instance.wrapperComponent;
    if (!ref || !wrapper) return;
    const fit = fitTransform(
      { width: wrapper.offsetWidth, height: wrapper.offsetHeight },
      { width: canvasWidth, height: canvasHeight },
      {
        padding: FIT_PADDING_PX,
        reservedBottom: ISLAND_RESERVED_PX,
        minScale: MIN_SCALE,
        maxScale: MAX_SCALE,
      },
    );
    if (fit) ref.setTransform(fit.x, fit.y, fit.scale, ZOOM_ANIMATION_MS);
  };

  /**
   * Keep the internal viewport ref working while also exposing it to a
   * sibling pane through `viewportRef`.
   */
  const handleViewportRef = (instance: ReactZoomPanPinchContentRef | null) => {
    const viewport = instance as unknown as ReactZoomPanPinchRef | null;
    transformRef.current = viewport;
    assignRef(viewportRef, viewport);
  };

  /**
   * Gently pan the requested segment into view at the current scale only when
   * it lies outside the comfortable visible area of the canvas. Segments
   * already visible stay put so selecting lines never causes the page to jump.
   * Keyed on the nonce so each request is evaluated once; a missing segment or
   * viewport is silently ignored.
   */
  const focusNonce = focusRequest?.nonce;
  useEffect(() => {
    if (!focusRequest) return;
    const segment = lines.find((line) => line.id === focusRequest.segmentId);
    if (!segment) return;
    let segmentPoints = normalizeGeometryPoints(segment.points);
    if (segmentPoints.length === 0) {
      segmentPoints = normalizeGeometryPoints(segment.mask);
    }
    if (segmentPoints.length === 0) return;
    const viewport = transformRef.current;
    const host = hostRef.current;
    if (!viewport || !host) return;
    const viewWidth = host.clientWidth;
    const viewHeight = host.clientHeight;
    if (!viewWidth || !viewHeight) return;
    const next = computeGentleFocusTransform(
      segmentPoints,
      { width: viewWidth, height: viewHeight },
      currentTransform(viewport),
    );
    if (!next) return;
    viewport.setTransform(
      next.positionX,
      next.positionY,
      next.scale,
      FOCUS_ANIMATION_MS,
    );
    // Keyed on the nonce by design: lines and refs are read, not watched.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusNonce]);

  return (
    <div
      className={`pe-canvas-host${spaceHeld ? " pe-canvas-host--panning" : ""}${
        transforming ? " pe-canvas-host--transforming" : ""
      }`}
      ref={hostRef}
      onContextMenu={(event) => {
        event.preventDefault();
        if (!props.onContextMenuAt) return;
        const target = event.target;
        if (!(target instanceof Element)) return;
        // The tool island and other controls over the canvas are not the page.
        if (
          target.closest("button, input, select, textarea, [role='toolbar']")
        ) {
          return;
        }
        const box = target.closest("[data-line-id]");
        props.onContextMenuAt(
          event.clientX,
          event.clientY,
          box?.getAttribute("data-line-id") ?? null,
        );
      }}
      // Every new press starts out as a click; only panning past the threshold
      // below turns it into a drag. Also release focus from any external form
      // control (select/input/textarea) so Cmd/Ctrl+Z immediately reaches the
      // canvas undo stack after drawing or moving lines.
      onPointerDownCapture={(event) => {
        panMovedRef.current = false;
        drag.swallowClickRef.current = false;
        const target = event.target;
        if (
          target instanceof Element &&
          !target.closest("input, select, textarea, [contenteditable]")
        ) {
          const active = window.document.activeElement;
          if (
            active instanceof HTMLInputElement ||
            active instanceof HTMLTextAreaElement ||
            active instanceof HTMLSelectElement
          ) {
            active.blur();
          }
        }
      }}
      // A drag that panned the page ends in a click on whatever is under the
      // pointer; swallow it so releasing over a segment does not select it.
      onClickCapture={(event) => {
        if (!panMovedRef.current && !drag.swallowClickRef.current) return;
        panMovedRef.current = false;
        drag.swallowClickRef.current = false;
        event.stopPropagation();
      }}
    >
      <TransformWrapper
        ref={handleViewportRef}
        initialScale={1}
        minScale={MIN_SCALE}
        maxScale={MAX_SCALE}
        centerOnInit={false}
        limitToBounds={false}
        // Wheel zoom is handled by useSmoothWheelZoom (cursor-anchored glide).
        wheel={{ disabled: true }}
        pinch={{ step: 5, disabled: isDrawing }}
        doubleClick={{
          disabled: isDrawing,
          // A double-click on a box edits its points instead of zooming.
          excluded: ["pe-segment-shape", "pe-vertex-handle"],
          step: 0.65,
          mode: "zoomIn",
          animationTime: ZOOM_ANIMATION_MS,
        }}
        panning={{
          // A held Space outranks the drawing lockout: that is the whole point
          // of the override. Vertex dragging still wins over both, or the page
          // would slide while a handle is being moved.
          disabled:
            ((isDrawing || (shiftHeld && selectToolActive)) && !spaceHeld) ||
            drag.gesture !== null ||
            vertex.isVertexInteracting ||
            vertex.vertexInteractingRef.current,
          velocityDisabled: false,
          wheelPanning: false,
          // A plain left drag pans, from empty space or from a box that is
          // not selected: a page is nearly all boxes. Shift+drag (above) and
          // a plain press on a selected item (excluded below) are the canvas's.
          allowLeftClickPan: true,
          // Middle-drag is the mouse convention for panning. The right button
          // is left free for the context menu.
          allowMiddleClickPan: true,
          allowRightClickPan: false,
          // A plain left press on a selected box or picked point moves the
          // selection; the canvas marks that press, and only that press, so
          // Space+drag and middle-drag still pan from on top of one. The
          // click that ends a pan is swallowed above, so releasing over a
          // segment does not also select it.
          excluded: [PRESS_TAKEN_CLASS],
        }}
        zoomAnimation={{
          disabled: false,
          size: ZOOM_BUTTON_STEP,
          animationTime: ZOOM_ANIMATION_MS,
        }}
        velocityAnimation={{
          disabled: false,
          sensitivity: 1,
          animationTime: 350,
        }}
        alignmentAnimation={{
          disabled: false,
          sizeX: 0,
          sizeY: 0,
          animationTime: ZOOM_ANIMATION_MS,
        }}
        // A click after a wheel zoom must not fling the page: see zoomPanVelocity.
        onPanningStart={(ref, event) => {
          resetPanVelocityTracking(ref);
          panStartRef.current =
            "clientX" in event
              ? { x: event.clientX, y: event.clientY }
              : event.touches.length > 0
                ? { x: event.touches[0].clientX, y: event.touches[0].clientY }
                : null;
        }}
        onPanning={(_ref, event) => {
          const start = panStartRef.current;
          if (!start || panMovedRef.current) return;
          const point =
            "clientX" in event
              ? event
              : event.touches.length > 0
                ? event.touches[0]
                : null;
          if (!point) return;
          if (
            Math.hypot(point.clientX - start.x, point.clientY - start.y) >
            PAN_CLICK_THRESHOLD_PX
          ) {
            panMovedRef.current = true;
          }
        }}
        onTransformed={(ref, state) => {
          setZoomLevel(ref.state.scale);
          markTransforming();
          onTransformed?.({
            scale: state.scale,
            positionX: state.positionX,
            positionY: state.positionY,
          });
        }}
      >
        {({ resetTransform }) => (
          <>
            <PageEditorCanvasIsland
              tool={
                drawingRegion
                  ? "region"
                  : drawingSegmentRectangle
                    ? "rectangle"
                    : drawingPolygon
                      ? "polygon"
                      : drawingCut
                        ? "cut"
                        : "none"
              }
              canCut={Boolean(props.canCut)}
              onSelectTool={props.onSelectTool}
              onPickDrawMode={props.onPickDrawMode}
              canDelete={props.canDelete}
              onDeleteSelected={props.onDeleteSelected}
              zoomPercent={Math.round(zoomLevel * 100)}
              onZoomIn={() => zoomAnimated("in")}
              onZoomOut={() => zoomAnimated("out")}
              onFitToView={fitToView}
              onResetZoom={() => resetTransform()}
              panOverride={spaceHeld}
            />
            {segmentVertexEditEnabled && (
              <div className="pe-merge-bar pe-merge-bar--level" role="status">
                Editing points · Esc to exit
              </div>
            )}
            <PageEditorMergeBar
              count={props.selectedSegmentIds.length}
              busy={props.mergeBusy}
              error={props.mergeError}
              onMerge={props.onMergeSelected}
              onClear={props.onClearMergeSelection}
            />
            <TransformComponent
              wrapperStyle={{
                width: "100%",
                height: "100%",
                touchAction: "none",
              }}
              contentStyle={{ width: canvasWidth, height: canvasHeight }}
            >
              <CanvasSurface
                key={imageUrl}
                imageUrl={imageUrl}
                imageAlt={props.imageAlt}
                imageWidth={imageWidth}
                imageHeight={imageHeight}
                layout={props.layout}
                lines={lines}
                selectedSegmentId={selectedSegmentId}
                selectedSegmentIds={props.selectedSegmentIds}
                pairedSegmentIds={props.pairedSegmentIds}
                hoveredSegmentId={props.hoveredSegmentId}
                onHoverSegment={onHoverSegment}
                drawingRectangle={drawingRectangle}
                drawingPolygon={drawingPolygon}
                drawingCut={drawingCut}
                dragGesture={drag.gesture}
                onDragStart={drag.start}
                onDragMove={drag.move}
                draftStart={props.draftStart}
                draftEnd={draftEnd}
                draftPolygon={props.draftPolygon}
                draftPolygonCursor={draftPolygonCursor}
                onDraftPolygonCursor={setDraftPolygonCursor}
                settings={settings}
                zoomLevel={zoomLevel}
                onDraftStart={onDraftStart}
                onDraftMove={setDraftEnd}
                onRectangleDrawn={onRectangleDrawn}
                onPolygonPoint={onPolygonPoint}
                onPolygonComplete={onPolygonComplete}
                onSelectLine={onSelectLine}
                onSelectSegment={onSelectSegment}
                onEnterPoints={onEnterPoints}
                selectedRegionId={props.selectedRegionId}
                onSelectRegion={onSelectRegion}
                segmentVertexEditEnabled={segmentVertexEditEnabled}
                panOverride={spaceHeld}
                suppressBaselineSegmentId={vertex.editingSegmentId}
                vertexEditPoints={vertex.vertexEditPoints}
                draggedVertexIndex={vertex.draggedVertexIndex}
                pendingVertexIndex={vertex.pendingVertexIndex}
                selectedVertexIndices={props.selectedVertexIndices}
                onSelectVertex={vertex.selectVertex}
                onVertexPointerDown={vertex.onVertexPointerDown}
                onVertexClick={vertex.onVertexClick}
                onVertexPointerMove={vertex.onVertexPointerMove}
                onInsertVertexOnEdge={vertex.onInsertVertexOnEdge}
              />
            </TransformComponent>
          </>
        )}
      </TransformWrapper>
    </div>
  );
}
