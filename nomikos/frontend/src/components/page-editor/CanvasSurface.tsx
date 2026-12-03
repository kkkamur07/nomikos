import {
  memo,
  useCallback,
  useMemo,
  useState,
  type MouseEvent,
  type PointerEvent,
  type SyntheticEvent,
} from "react";
import type {
  LinePoint,
  LineResponse,
  PartLayoutResponse,
} from "../../api/client";
import { AuthenticatedImage } from "../AuthenticatedImage";
import {
  canvasHandleRadius,
  canvasStrokeWidth,
  insertPolygonVertexAtClick,
  points,
  rectanglePoints,
} from "./canvasGeometry";
import {
  BaselineLayer,
  DragOverlay,
  DraftPolygonLayer,
  RegionLayer,
  SegmentShape,
  VertexHandles,
  type SegmentLook,
} from "./CanvasLayers";
import type { PageEditorCanvasSettings } from "./pageEditorSettings";
import { isAdditiveClick, translatePoints } from "./segmentSelection";
import { segmentNumbersById, segmentsInNumberOrder } from "./segmentNumbering";
import {
  moveDelta,
  type DragGesture,
  type DragPress,
} from "./useCanvasDragGesture";
import { useStableCallback } from "./useStableCallback";

export type CanvasSurfaceProps = {
  imageUrl: string;
  imageAlt: string;
  imageWidth: number;
  imageHeight: number;
  layout: PartLayoutResponse;
  lines: LineResponse[];
  selectedSegmentId: string | null;
  /** Segments picked for a group action, empty unless there are two or more. */
  selectedSegmentIds: string[];
  pairedSegmentIds: Set<string>;
  hoveredSegmentId?: string | null;
  onHoverSegment?: (lineId: string | null) => void;
  drawingRectangle: boolean;
  drawingPolygon: boolean;
  /** The Cut tool is armed: segment clicks are swallowed, the drag cuts. */
  drawingCut?: boolean;
  /** A canvas-owned drag in progress (box select or cut), for drawing. */
  dragGesture?: DragGesture | null;
  /** A press the canvas may own; true when it started a drag. */
  onDragStart?: (point: LinePoint, press: DragPress) => boolean;
  onDragMove?: (point: LinePoint) => void;
  draftStart: LinePoint | null;
  draftEnd: LinePoint | null;
  draftPolygon: LinePoint[];
  draftPolygonCursor: LinePoint | null;
  onDraftPolygonCursor: (point: LinePoint | null) => void;
  settings: PageEditorCanvasSettings;
  zoomLevel: number;
  onDraftStart: (point: LinePoint) => void;
  onDraftMove: (point: LinePoint) => void;
  onRectangleDrawn: (point: LinePoint) => void;
  onPolygonPoint: (point: LinePoint) => void;
  onPolygonComplete: () => void;
  onSelectLine: (lineId: string) => void;
  /** ``additive`` is a shift-click or cmd/ctrl-click: toggle, do not replace. */
  onSelectSegment: (lineId: string, additive: boolean) => void;
  /** Double-click on a box: edit its points (point level). */
  onEnterPoints?: (lineId: string) => void;
  /** The region (block) picked on the canvas, ADR 0011. */
  selectedRegionId?: string | null;
  onSelectRegion?: (regionId: string) => void;
  /** Point level: the selected box shows its vertices and gestures pick them. */
  segmentVertexEditEnabled: boolean;
  /**
   * Space is held, so the pointer belongs to the pan gesture no matter which
   * tool is armed. Drawing handlers stand down rather than the tool switching,
   * which is what makes the pan temporary instead of a mode change.
   */
  panOverride: boolean;
  suppressBaselineSegmentId: string | null;
  vertexEditPoints: LinePoint[] | null;
  draggedVertexIndex: number | null;
  pendingVertexIndex: number | null;
  selectedVertexIndices?: readonly number[];
  onVertexPointerDown: (
    vertexIndex: number,
    event: PointerEvent<SVGCircleElement>,
  ) => void;
  onVertexClick: (vertexIndex: number, event: MouseEvent<SVGElement>) => void;
  onVertexPointerMove: (point: LinePoint) => void;
  onInsertVertexOnEdge: (nextPoints: LinePoint[]) => void;
  onSelectVertex: (vertexIndex: number | null) => void;
};

type StrokeSettings = Pick<
  PageEditorCanvasSettings,
  "overlayStrokeWidth" | "baselineStrokeWidth" | "handleSize"
>;

/** Stroke and handle sizes for one zoom level, in image units. */
function canvasScale(
  settings: StrokeSettings,
  zoomLevel: number,
  canvasMax: number,
) {
  const stroke = (base: number) =>
    canvasStrokeWidth(base, zoomLevel, settings.overlayStrokeWidth, canvasMax);
  const handle = (base: number) =>
    canvasHandleRadius(
      base,
      zoomLevel,
      settings.handleSize,
      settings.overlayStrokeWidth,
      canvasMax,
    );
  const baseline = (manual: boolean) =>
    stroke((manual ? 1.0 : 1.2) * settings.baselineStrokeWidth);
  return { stroke, handle, baseline };
}

type CanvasScale = ReturnType<typeof canvasScale>;

function segmentLook(
  selected: boolean,
  paired: boolean,
  fillOpacity: number,
  stroke: (base: number) => number,
): SegmentLook {
  const fill = (r: number, g: number, b: number) =>
    `rgba(${r}, ${g}, ${b}, ${fillOpacity})`;
  if (selected) {
    return {
      fill: fill(180, 0, 0),
      stroke: "var(--red, #b40000)",
      strokeWidth: stroke(2.2),
    };
  }
  if (paired) {
    return {
      fill: fill(4, 120, 87),
      stroke: "rgba(4, 120, 87, 0.75)",
      strokeWidth: stroke(1.8),
    };
  }
  return {
    fill: fill(180, 83, 9),
    stroke: "rgba(180, 83, 9, 0.55)",
    strokeWidth: stroke(1.6),
  };
}

/** The three looks a segment can have, rebuilt only when the zoom or settings change. */
function useSegmentLooks(
  fillOpacity: number,
  stroke: (base: number) => number,
) {
  return useMemo(
    () => ({
      selected: segmentLook(true, false, fillOpacity, stroke),
      paired: segmentLook(false, true, fillOpacity, stroke),
      plain: segmentLook(false, false, fillOpacity, stroke),
    }),
    [fillOpacity, stroke],
  );
}

function surfaceCursor(
  props: Pick<
    CanvasSurfaceProps,
    | "panOverride"
    | "drawingRectangle"
    | "drawingPolygon"
    | "drawingCut"
    | "segmentVertexEditEnabled"
  >,
  vertexInteracting: boolean,
): string {
  if (props.panOverride) return "grab";
  if (props.drawingRectangle || props.drawingPolygon || props.drawingCut) {
    return "crosshair";
  }
  if (vertexInteracting) return "grabbing";
  return "default";
}

/** Image coordinates of a pointer event on the canvas. */
function eventPoint(
  event: MouseEvent<SVGElement> | PointerEvent<SVGElement>,
  canvasWidth: number,
  canvasHeight: number,
): LinePoint {
  const svg = event.currentTarget.ownerSVGElement ?? event.currentTarget;
  const rect = svg.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) {
    return [event.clientX, event.clientY];
  }
  return [
    Math.round(((event.clientX - rect.left) / rect.width) * canvasWidth),
    Math.round(((event.clientY - rect.top) / rect.height) * canvasHeight),
  ];
}

/**
 * The SVG drawing handlers. Each stands down while Space pans, and only acts
 * for the tool that is armed.
 */
function useDrawingHandlers(
  props: CanvasSurfaceProps,
  toPoint: (
    event: MouseEvent<SVGElement> | PointerEvent<SVGElement>,
  ) => LinePoint,
  vertexInteracting: boolean,
) {
  const { panOverride, drawingRectangle, drawingPolygon, draftStart } = props;
  const drawsRectangle = !panOverride && drawingRectangle;
  const drawsPolygon = !panOverride && drawingPolygon;
  return {
    onPointerDown: (event: PointerEvent<SVGSVGElement>) => {
      if (drawsRectangle) {
        event.stopPropagation();
        props.onDraftStart(toPoint(event));
        return;
      }
      if (panOverride || !(event.target instanceof Element)) return;
      const pressedLine = event.target.closest("[data-line-id]");
      const press: DragPress = {
        button: event.button,
        shiftKey: event.shiftKey,
        metaKey: event.metaKey,
        ctrlKey: event.ctrlKey,
        lineId: pressedLine?.getAttribute("data-line-id") ?? null,
      };
      if (!props.onDragStart?.(toPoint(event), press)) return;
      event.stopPropagation();
      // A cancelled pointerdown sends no mousedown, which is where the pan
      // library would otherwise start dragging the page under this gesture.
      event.preventDefault();
    },
    onPointerMove: (event: PointerEvent<SVGSVGElement>) => {
      if (panOverride) return;
      if (props.dragGesture) {
        event.stopPropagation();
        // Captured only once it is a drag: a captured press would send its
        // click to the canvas, and a Shift+click must still reach the segment.
        if (props.dragGesture.moved) {
          event.currentTarget.setPointerCapture?.(event.pointerId);
        }
        props.onDragMove?.(toPoint(event));
        return;
      }
      if (drawingPolygon) props.onDraftPolygonCursor(toPoint(event));
      if (vertexInteracting) {
        event.stopPropagation();
        props.onVertexPointerMove(toPoint(event));
        return;
      }
      if (!drawsRectangle || !draftStart) return;
      event.stopPropagation();
      props.onDraftMove(toPoint(event));
    },
    onPointerUp: (event: PointerEvent<SVGSVGElement>) => {
      if (!drawsRectangle || !draftStart) return;
      event.stopPropagation();
      props.onRectangleDrawn(toPoint(event));
    },
    onClick: (event: MouseEvent<SVGSVGElement>) => {
      // Shapes stop their own clicks, so what reaches here is empty space:
      // at point level that clears the picked vertices.
      if (!drawsPolygon) {
        if (props.segmentVertexEditEnabled && !panOverride) {
          props.onSelectVertex(null);
        }
        return;
      }
      event.stopPropagation();
      props.onPolygonPoint(toPoint(event));
    },
    onDoubleClick: (event: MouseEvent<SVGSVGElement>) => {
      if (!drawsPolygon) return;
      event.stopPropagation();
      props.onPolygonComplete();
    },
  };
}

/**
 * The canvas size: the image's natural size once it has loaded, the page's
 * recorded size until then.
 */
function useNaturalSize(imageWidth: number, imageHeight: number) {
  const [naturalSize, setNaturalSize] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const onLoad = useCallback((event: SyntheticEvent<HTMLImageElement>) => {
    const { naturalWidth, naturalHeight } = event.currentTarget;
    if (naturalWidth > 0 && naturalHeight > 0) {
      setNaturalSize({ width: naturalWidth, height: naturalHeight });
    }
  }, []);
  return {
    width: naturalSize?.width ?? imageWidth,
    height: naturalSize?.height ?? imageHeight,
    onLoad,
  };
}

/** The shape being drawn: a dragged rectangle or a polygon in progress. */
function DraftLayer({
  props,
  scale,
}: {
  props: CanvasSurfaceProps;
  scale: CanvasScale;
}) {
  const draftRectangle =
    props.drawingRectangle && props.draftStart && props.draftEnd
      ? rectanglePoints(props.draftStart, props.draftEnd)
      : null;
  return (
    <>
      {draftRectangle && (
        <polygon
          aria-label="Draft rectangle segment"
          points={points(draftRectangle)}
          fill="rgba(13, 31, 60, 0.12)"
          stroke="rgba(13, 31, 60, 0.75)"
          strokeWidth={scale.stroke(2)}
          strokeDasharray={`${scale.stroke(6)},${scale.stroke(3)}`}
        />
      )}
      {props.drawingPolygon && props.draftPolygon.length > 0 && (
        <DraftPolygonLayer
          draftPolygon={props.draftPolygon}
          cursor={props.draftPolygonCursor}
          stroke={scale.stroke}
          handleRadius={scale.handle(2.2)}
        />
      )}
    </>
  );
}

function CanvasSurfaceInner(props: CanvasSurfaceProps) {
  const {
    imageWidth,
    imageHeight,
    lines,
    selectedSegmentId,
    selectedSegmentIds,
    pairedSegmentIds,
    settings,
    zoomLevel,
    segmentVertexEditEnabled,
    vertexEditPoints,
    draggedVertexIndex,
  } = props;
  const {
    width: canvasWidth,
    height: canvasHeight,
    onLoad,
  } = useNaturalSize(imageWidth, imageHeight);
  const canvasMax = Math.max(canvasWidth, canvasHeight);

  const scale = useMemo(
    () => canvasScale(settings, zoomLevel, canvasMax),
    [settings, zoomLevel, canvasMax],
  );
  const looks = useSegmentLooks(settings.segmentFillOpacity, scale.stroke);
  const toPoint = useCallback(
    (event: MouseEvent<SVGElement> | PointerEvent<SVGElement>) =>
      eventPoint(event, canvasWidth, canvasHeight),
    [canvasWidth, canvasHeight],
  );
  const edgeHitDistance = Math.max(scale.handle(3.5), scale.stroke(10));
  const vertexInteracting =
    props.pendingVertexIndex !== null || draggedVertexIndex !== null;
  const orderedLines = useMemo(() => segmentsInNumberOrder(lines), [lines]);
  const segmentNumbers = useMemo(() => segmentNumbersById(lines), [lines]);
  const mergeGroup = useMemo(
    () => new Set(selectedSegmentIds),
    [selectedSegmentIds],
  );

  const onSegmentClick = useStableCallback(
    (
      lineId: string,
      segmentPoints: LinePoint[],
      event: MouseEvent<SVGPolygonElement>,
    ) => {
      event.stopPropagation();
      // The Cut tool owns the press; the click it ends in selects nothing.
      if (props.drawingCut) return;
      const owner = segmentVertexEditEnabled && lineId === selectedSegmentId;
      if (owner) {
        // At point level a click on the box's edge adds a vertex there; a
        // click anywhere else inside it is empty space for its vertices.
        const nextPoints =
          segmentPoints.length >= 3
            ? insertPolygonVertexAtClick(
                segmentPoints,
                toPoint(event),
                edgeHitDistance,
              )
            : null;
        if (nextPoints) props.onInsertVertexOnEdge(nextPoints);
        else props.onSelectVertex(null);
        return;
      }
      // Another box: at point level this leaves it and selects that box.
      props.onSelectSegment(
        lineId,
        !segmentVertexEditEnabled && isAdditiveClick(event),
      );
    },
  );
  const onSegmentDoubleClick = useStableCallback((lineId: string) => {
    if (props.drawingCut || props.drawingPolygon || props.drawingRectangle) {
      return;
    }
    props.onEnterPoints?.(lineId);
  });
  // A move in progress draws its boxes where they will land.
  const dragDelta = moveDelta(props.dragGesture ?? null);
  const movingIds = useMemo(
    () => new Set(dragDelta ? (props.dragGesture?.movingIds ?? []) : []),
    [dragDelta, props.dragGesture?.movingIds],
  );
  const handlers = useDrawingHandlers(props, toPoint, vertexInteracting);
  const hoverStrokeWidth = scale.stroke(2.4);
  const onHoverSegment = useStableCallback((lineId: string | null) =>
    props.onHoverSegment?.(lineId),
  );

  return (
    <div
      style={{
        position: "relative",
        width: canvasWidth,
        height: canvasHeight,
        background: "#fff",
        boxShadow: "0 8px 40px rgba(0, 0, 0, 0.5)",
      }}
    >
      <AuthenticatedImage
        compact
        src={props.imageUrl}
        alt={props.imageAlt}
        onLoad={onLoad}
        style={{
          display: "block",
          width: canvasWidth,
          height: canvasHeight,
          userSelect: "none",
          pointerEvents: "none",
        }}
      />
      <svg
        role="group"
        aria-label="Page geometry canvas"
        viewBox={`0 0 ${canvasWidth} ${canvasHeight}`}
        {...handlers}
        style={{
          position: "absolute",
          inset: 0,
          width: canvasWidth,
          height: canvasHeight,
          cursor: surfaceCursor(props, vertexInteracting),
          touchAction: "none",
        }}
      >
        {settings.showLayoutBlocks && (
          <RegionLayer
            blocks={props.layout.blocks}
            selectedRegionId={props.selectedRegionId ?? null}
            selectable={
              !props.drawingRectangle &&
              !props.drawingPolygon &&
              !props.drawingCut
            }
            panOverride={props.panOverride}
            canvasMax={canvasMax}
            stroke={scale.stroke}
            onSelectRegion={props.onSelectRegion}
          />
        )}
        {orderedLines.map((line) => {
          const selected = line.id === selectedSegmentId;
          const grouped = mergeGroup.has(line.id);
          const paired = pairedSegmentIds.has(line.id);
          return (
            <SegmentShape
              key={line.id}
              line={line}
              segmentNumber={segmentNumbers.get(line.id)}
              selected={selected}
              grouped={grouped}
              paired={paired}
              segmentPoints={
                dragDelta && movingIds.has(line.id)
                  ? translatePoints(line.points, dragDelta)
                  : selected && vertexEditPoints && vertexEditPoints.length >= 3
                    ? vertexEditPoints
                    : line.points
              }
              // A group member reads as selected. Only the anchor is *the*
              // selected segment, though: vertex editing and the transcription
              // strip are about one segment and must not follow a group of six.
              look={
                selected || grouped
                  ? looks.selected
                  : paired
                    ? looks.paired
                    : looks.plain
              }
              hovered={line.id === props.hoveredSegmentId}
              hoverStrokeWidth={hoverStrokeWidth}
              editable={selected && segmentVertexEditEnabled}
              movable={(selected || grouped) && !segmentVertexEditEnabled}
              onClick={onSegmentClick}
              onDoubleClick={onSegmentDoubleClick}
              onActivate={props.onSelectSegment}
              onHover={onHoverSegment}
            />
          );
        })}
        {settings.showBaselines && (
          <BaselineLayer
            orderedLines={orderedLines}
            suppressSegmentId={props.suppressBaselineSegmentId}
            manualStroke={scale.baseline(true)}
            machineStroke={scale.baseline(false)}
            onSelectLine={props.onSelectLine}
          />
        )}
        <DraftLayer props={props} scale={scale} />
        {props.dragGesture?.moved && (
          <DragOverlay
            kind={props.dragGesture.kind}
            start={props.dragGesture.start}
            end={props.dragGesture.end}
            stroke={scale.stroke}
          />
        )}
        {segmentVertexEditEnabled && selectedSegmentId && vertexEditPoints && (
          <VertexHandles
            segmentId={selectedSegmentId}
            vertexPoints={vertexEditPoints}
            selectedVertexIndices={props.selectedVertexIndices}
            dragging={draggedVertexIndex !== null}
            stroke={scale.stroke}
            handleRadius={scale.handle}
            onPointerDown={props.onVertexPointerDown}
            onClickVertex={props.onVertexClick}
            onSelectVertex={props.onSelectVertex}
          />
        )}
      </svg>
    </div>
  );
}

export const CanvasSurface = memo(CanvasSurfaceInner);
