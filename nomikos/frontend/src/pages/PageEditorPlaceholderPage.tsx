import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "next/navigation";
import type {
  DocumentPartResponse,
  LayoutPoint,
  DocumentWithPartsResponse,
  DocumentWorkflow,
} from "../api/client";
import { invalidateAfter } from "../api/resources";
import { useHostPreference } from "../inference";
import { PageEditorCanvas } from "../components/page-editor/PageEditorCanvas";
import type { DrawTool } from "../components/page-editor/PageEditorCanvasIsland";
import { PageEditorRegionPanel } from "../components/page-editor/PageEditorRegionPanel";
import { PageEditorSplitPane } from "../components/page-editor/PageEditorSplitPane";
import {
  confirmLeaveWithUnsavedRows,
  PageEditorTranscriptEditor,
} from "../components/page-editor/PageEditorTranscriptEditor";
import {
  prunedGroup,
  selectedSegmentIdsOf,
} from "../components/page-editor/segmentSelection";
import {
  PageEditorContextMenu,
  pageEditorMenuItems,
} from "../components/page-editor/PageEditorContextMenu";
import {
  PageEditorShortcutSheet,
  useShortcutSheet,
} from "../components/page-editor/PageEditorShortcutSheet";
import { PageEditorPageRailSlot } from "../components/page-editor/PageEditorPageRailSlot";
import { PageEditorShell } from "../components/page-editor/PageEditorShell";
import {
  loadPageEditorSettings,
  savePageEditorSettings,
} from "../components/page-editor/pageEditorSettings";
import {
  PageEditorStatusAlerts,
  hasPageEditorStatusAlerts,
} from "../components/page-editor/PageEditorStatusAlerts";
import { PageEditorInferenceBanner } from "../components/page-editor/PageEditorInferenceBanner";
import { PageEditorToolbar } from "../components/page-editor/PageEditorToolbar";
import { PageEditorTranscriptionPdfSlot } from "../components/page-editor/PageEditorTranscriptionPdfWrap";
import { PageEditorBaselineBar } from "../components/page-editor/PageEditorBaselineBar";
import { PageEditorCanvasHint } from "../components/page-editor/PageEditorCanvasHint";
import type { CanvasEdit } from "../components/page-editor/editUndo";
import { canvasHintFor } from "../components/page-editor/canvasHint";
import { transcriptionStripView } from "../components/page-editor/transcriptionStripView";
import { rectanglePoints } from "../components/page-editor/canvasGeometry";
import {
  useDocumentPaging,
  useLayoutMutations,
  useLineReorder,
  usePageEditorData,
  usePageEditorJobQueue,
  usePageEditorRunState,
  usePageTurns,
  usePairingState,
  useRegions,
  useSegmentEdits,
  useSegmentHealth,
} from "../components/page-editor/hooks";
import { useEditorDrawState } from "../components/page-editor/hooks/useEditorDrawState";
import { useEditorSelection } from "../components/page-editor/hooks/useEditorSelection";
import {
  deleteHandler,
  useEditorShortcuts,
} from "../components/page-editor/hooks/useEditorShortcuts";
import { useLineTag } from "../components/page-editor/hooks/useLineTag";
import {
  layoutWithoutTag,
  linesWithoutTag,
  useTags,
  withoutDeletedTags,
} from "../components/page-editor/hooks/useTags";
import { TagsContext } from "../components/page-editor/tagsContext";
import {
  approvedText,
  modelTranscriptionForLine,
  segmentIdsWithGroundTruth,
} from "../components/page-editor/hooks/utils";
import { scriptFontAttributes } from "../components/document/scriptFonts";
import { scriptFromModelHint } from "../utils/scriptDirection";

function documentHrefFor(
  projectId: string | undefined,
  documentId: string | undefined,
): string {
  return projectId && documentId
    ? `/projects/${projectId}/documents/${documentId}`
    : "/projects";
}

/** The document and page together, once both have loaded. */
function loadedPage(
  document: DocumentWithPartsResponse | null,
  part: DocumentPartResponse | null,
) {
  return document && part ? { document, part } : null;
}

function unavailableDescriptionFor(
  error: string | null,
  document: DocumentWithPartsResponse | null,
  part: DocumentPartResponse | null,
): string | null {
  if (error) return error;
  return loadedPage(document, part)
    ? null
    : "This document part was not found.";
}

export function PageEditorPlaceholderPage() {
  const {
    projectId,
    documentId,
    partId: routePartId,
  } = useParams<{
    projectId: string;
    documentId: string;
    partId: string;
  }>() ?? {};

  const draw = useEditorDrawState();
  const [actionsOpen, setActionsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [segmentHealthOpen, setSegmentHealthOpen] = useState(false);
  const [canvasSettings, setCanvasSettings] = useState(loadPageEditorSettings);
  const [transcriptionPdfOpen, setTranscriptionPdfOpen] = useState(false);
  const [transcriptionPdfRefreshKey, setTranscriptionPdfRefreshKey] =
    useState(0);
  // The canvas zoom as of its last transform, so an arrow nudge moves the
  // same distance on screen at any zoom. A ref: nothing renders from it.
  const zoomLevelRef = useRef(1);
  // The vertex picks go with a whole-list edit; selection is built below.
  const clearVerticesRef = useRef<() => void>(() => {});
  // The platform refused a submission because no **inference host** had
  // capacity. Held on the page, not in a toast: it is an explanation to act on.
  const [submissionRefusal, setSubmissionRefusal] = useState<string | null>(
    null,
  );
  const [hoveredSegmentId, setHoveredSegmentId] = useState<string | null>(null);
  const shortcutSheet = useShortcutSheet();
  // The right-click menu, at the pointer in viewport pixels.
  const [contextMenu, setContextMenu] = useState<{
    x: number;
    y: number;
  } | null>(null);
  const [focusRequest, setFocusRequest] = useState<{
    segmentId: string;
    nonce: number;
  } | null>(null);

  // The page the editor is on. The route seeds it and mirrors it back, but the
  // editor turns pages by changing this rather than by re-entering the route,
  // so the toolbar, the page rail and the focused control survive a page turn.
  const { activePartId: partId, goToPart: goToPartUnguarded } =
    useDocumentPaging({
      projectId,
      documentId,
      routePartId,
    });

  const editorData = usePageEditorData(projectId, documentId, partId, () => {
    draw.resetDrawing();
    clearVerticesRef.current();
    setHoveredSegmentId(null);
    setFocusRequest(null);
  });
  const {
    document,
    setDocument,
    part,
    layout,
    setLayout,
    lines,
    setLines,
    loading,
    partLoading,
    error,
    layoutError,
    lineError,
    setLineError,
    transcriptionLayers,
    setTranscriptionLayers,
    selectedTranscriptionLayerId,
    setSelectedTranscriptionLayerId,
    groundTruthTranscriptionId,
    textLines,
    setTextLines,
    pairingProgress,
    setPairingProgress,
    pairingError,
    setPairingError,
    transcribeModels,
    selectedTranscribeModelId,
    setSelectedTranscribeModelId,
    segmentModels,
    selectedSegmentModelId,
    setSelectedSegmentModelId,
    parts,
    partIndex,
  } = editorData;

  // A page turn drops the rows on screen: ask first while any holds unsaved text.
  const goToPart = useCallback(
    (id: string) => {
      if (!confirmLeaveWithUnsavedRows(lines.map((line) => line.id))) return;
      goToPartUnguarded(id);
    },
    [lines, goToPartUnguarded],
  );

  const pageTurns = usePageTurns(parts, partId, goToPart);

  const segmentHealth = useSegmentHealth({
    projectId,
    documentId,
    partId,
    open: segmentHealthOpen,
    lines,
    setLines,
  });

  const jobQueue = usePageEditorJobQueue();
  const hostPreference = useHostPreference();

  /** Turn the account setting off, from the install prompt's escape hatch. */
  function preferCloudInferencePermanently() {
    void hostPreference.setPreferLocalInference(false);
  }

  // Unified page Undo stack bridge so committed transcript text edits record
  // onto the same chronological stack as canvas/region edits.
  const recordTextEditRef = useRef<(edit: CanvasEdit) => void>(() => {});
  const trackPendingWriteRef = useRef<<T>(promise: Promise<T>) => Promise<T>>(
    (promise) => promise,
  );
  const recordTextEdit = useCallback(
    (edit: CanvasEdit) => recordTextEditRef.current(edit),
    [],
  );
  const trackPendingWrite = useCallback(
    <T,>(promise: Promise<T>) => trackPendingWriteRef.current(promise),
    [],
  );

  const pairing = usePairingState({
    projectId,
    documentId,
    partId,
    lines,
    setLines,
    transcriptionLayers,
    setTranscriptionLayers,
    selectedTranscriptionLayerId,
    setSelectedTranscriptionLayerId,
    groundTruthTranscriptionId,
    setTextLines,
    setPairingProgress,
    setPairingError,
    selectedTranscribeModelId,
    setSubmissionRefusal,
    trackJobAndWait: jobQueue.trackAndWait,
    onRecordEdit: recordTextEdit,
    trackPendingWrite,
  });

  // The vocabulary as of the last render. Undo reads it to leave out a tag
  // deleted since the edit it replays was recorded (ADR 0015).
  const liveTagIdsRef = useRef<ReadonlyMap<string, unknown> | null>(null);
  const isLiveTag = useCallback(
    (tagId: string) => liveTagIdsRef.current?.has(tagId) ?? true,
    [],
  );
  const layoutMutations = useLayoutMutations({
    projectId,
    documentId,
    partId,
    layout,
    setLayout,
    lines,
    setLines,
    setLineError,
    setTextLines,
    setPairingProgress,
    setPairingError,
    selectedSegmentId: pairing.selectedSegmentId,
    setSelectedSegmentId: pairing.setSelectedSegmentId,
    setApprovedTextDraft: pairing.setApprovedTextDraft,
    selectedSegmentModelId,
    onDrawComplete: () => draw.setDrawMode("none"),
    setSubmissionRefusal,
    trackJobAndWait: jobQueue.trackAndWait,
    subscribeToJobCompletion: jobQueue.subscribeToJobCompletion,
    isLiveTag,
  });
  recordTextEditRef.current = layoutMutations.recordEdit;
  trackPendingWriteRef.current = layoutMutations.trackPendingWrite;

  const lineReorder = useLineReorder({
    projectId,
    documentId,
    partId,
    lines,
    setLines,
    onError: setLineError,
    onRecordEdit: layoutMutations.recordEdit,
    trackPendingWrite: layoutMutations.trackPendingWrite,
    onReordered: () => {
      if (projectId && documentId) {
        invalidateAfter.partContentChanged(projectId, documentId);
      }
    },
  });

  const segmentEdits = useSegmentEdits({
    projectId,
    documentId,
    partId,
    lines,
    setLines,
    setTextLines,
    setPairingProgress,
    setLineError,
    pairing,
    onLinesReplaced: () => clearVerticesRef.current(),
    onClearEditStacks: layoutMutations.clearEditStacks,
    editRevision: layoutMutations.recordedEditRevision,
  });
  const undoOffer = segmentEdits.undoOffer;
  const segmentMerge = segmentEdits.merge;
  const groupSize = pairing.selectedSegmentIds.length;

  // A merge, a delete or a re-segment replaces the line list. Ids the group
  // still names would be a 404 on the next merge, so they go with them.
  useEffect(() => {
    const kept = prunedGroup(
      pairing.selectedSegmentIds,
      lines.map((line) => line.id),
    );
    if (kept !== pairing.selectedSegmentIds) {
      pairing.setSelectedSegmentIds(kept);
    }
  }, [lines, pairing]);

  const regions = useRegions({
    projectId,
    documentId,
    partId,
    layout,
    setLayout,
    lines,
    setLines,
    onRecordEdit: layoutMutations.recordRegionEdit,
    trackPendingWrite: layoutMutations.trackPendingWrite,
  });
  const { selectedRegionId, setSelectedRegionId } = regions;
  // A deleted tag leaves this page's regions, segments and spans at once;
  // the server cleared it from the saved rows already.
  const projectTags = useTags(projectId, (tagId) => {
    setLayout((current) => layoutWithoutTag(current, tagId));
    setLines((current) => linesWithoutTag(current, tagId));
  });
  liveTagIdsRef.current = projectTags.byId;
  const setLineTag = useLineTag({
    projectId,
    documentId,
    partId,
    lines,
    setLines,
    setLineError,
  });

  const { selectedLineId, segmenting, replaceWithManualLine } = layoutMutations;
  const {
    selectedSegmentId,
    ocrRunning,
    ocrScope,
    selectedSegment,
    selectedSegmentNumber,
  } = pairing;

  const { resetDrawing } = draw;
  const resetTools = useCallback(() => {
    resetDrawing();
    setActionsOpen(false);
  }, [resetDrawing]);

  const selection = useEditorSelection({
    lines,
    layoutLines: layout.lines,
    pairing,
    mutations: layoutMutations,
    setSelectedRegionId,
    resetTools,
    setLineError,
  });
  clearVerticesRef.current = () => selection.selectVertex(null);
  const pointLevel = selection.level === "points";

  const pairedIds = useMemo(() => segmentIdsWithGroundTruth(lines), [lines]);
  const runState = usePageEditorRunState({ segmenting, ocrRunning, ocrScope });

  function pickDrawMode(nextMode: DrawTool) {
    draw.toggleDrawMode(nextMode);
    setActionsOpen(false);
  }

  // G arms the Region tool and T toggles the side-by-side transcript pane.
  // Kept here rather than in the shared shortcut hook, with the same rule
  // that hook applies: never while typing.
  const pickDrawModeRef = useRef(pickDrawMode);
  pickDrawModeRef.current = pickDrawMode;
  const canvasSettingsRef = useRef(canvasSettings);
  canvasSettingsRef.current = canvasSettings;
  const selectedSegmentIdRef = useRef(selectedSegmentId);
  selectedSegmentIdRef.current = selectedSegmentId;
  // Set when the keyboard opens the pane, read once by the pane as it mounts
  // so the selected row takes focus.
  const transcriptFocusOnOpenRef = useRef(false);
  const toggleSideBySideRef = useRef<(focusRow?: boolean) => void>(() => {});
  toggleSideBySideRef.current = (focusRow = false) => {
    const current = canvasSettingsRef.current;
    transcriptFocusOnOpenRef.current = focusRow && !current.sideBySide;
    const next = { ...current, sideBySide: !current.sideBySide };
    setCanvasSettings(next);
    savePageEditorSettings(next);
  };
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === "g") {
        event.preventDefault();
        pickDrawModeRef.current("region");
        return;
      }
      if (key === "t") {
        event.preventDefault();
        toggleSideBySideRef.current(true);
      }
    }
    // Enter on the selected canvas segment goes to its transcript row,
    // opening the pane first. Captured: the segment stops Enter itself.
    function onEnterCapture(event: KeyboardEvent) {
      if (event.key !== "Enter" || event.ctrlKey || event.metaKey) return;
      if (event.altKey || event.shiftKey) return;
      const target = event.target;
      if (!(target instanceof Element)) return;
      if (!target.matches('.pe-segment-shape[aria-current="true"]')) return;
      if (!canvasSettingsRef.current.sideBySide) {
        toggleSideBySideRef.current(true);
        return;
      }
      const lineId = selectedSegmentIdRef.current;
      window.document
        .querySelector<HTMLTextAreaElement>(
          `.pe-transcript-row[data-line-id="${lineId}"] textarea`,
        )
        ?.focus();
    }
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keydown", onEnterCapture, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keydown", onEnterCapture, true);
    };
  }, []);

  const completeDraftPolygon = () =>
    draw.completeDraftPolygon(replaceWithManualLine);

  const shortcutInput = {
    selectedSegmentId,
    selectedLineId,
    pointLevel,
    selectedVertexCount: selection.selectedVertexIndices.length,
    segmentGroupSize: groupSize,
    onPickDrawMode: pickDrawMode,
    onSelectTool: resetTools,
    canCut: Boolean(selectedSegmentId) && groupSize === 0,
    onRemoveSelectedVertices: selection.removeSelectedVertices,
    onDeleteSelection: selection.deleteSelection,
    onDeleteGroup: segmentEdits.deleteSelectedGroup,
    // An armed tool goes first (back to Select, selection kept); then Esc
    // steps out of the selection one layer at a time.
    onEscape: () =>
      draw.drawMode !== "none" ? resetTools() : selection.escape(),
    onMerge: groupSize >= 2 ? segmentEdits.mergeSelected : undefined,
    onSelectAll: selection.selectAll,
    canNudge: draw.drawMode === "none" && selection.canNudge,
    onNudge: selection.nudge,
    getZoomLevel: () => zoomLevelRef.current,
    // The Undo line stands only until a newer edit is recorded, so while it
    // shows it is the latest thing to take back.
    onUndo: () =>
      void (undoOffer.offer ? undoOffer.undo() : layoutMutations.undoEdit()),
    onRedo: () => void layoutMutations.redoEdit(),
    canCompletePolygon: draw.canCompletePolygon,
    onCompletePolygon: completeDraftPolygon,
    onPreviousPage: pageTurns.turnBack,
    onNextPage: pageTurns.turnForward,
  };
  useEditorShortcuts(shortcutInput);
  // The menu's Delete is the Delete key's: the group, the picked points, or
  // the one box, whichever the key would take now.
  const deleteNow = deleteHandler(shortcutInput);
  const canCut = Boolean(selectedSegmentId) && groupSize === 0;

  /**
   * Right-click: an armed draw tool is put down, then a box outside the selection becomes the selection first (at
   * page level); a selected box, empty space or point level keeps it.
   */
  function openContextMenu(x: number, y: number, lineId: string | null) {
    // An armed tool goes back to Select first, as V does; a half-drawn
    // polygon goes with it.
    if (draw.drawMode !== "none") resetTools();
    if (lineId && !pointLevel) {
      const selected = selectedSegmentIdsOf({
        anchorId: selectedSegmentId,
        groupIds: pairing.selectedSegmentIds,
      });
      if (!selected.includes(lineId)) selection.selectSegment(lineId);
    }
    setContextMenu({ x, y });
  }

  // Reads the selection as rendered, so a box selected by the right-click
  // counts once the page re-renders with the menu open.
  const contextMenuItems = pageEditorMenuItems({
    selectionCount: selectedSegmentIdsOf({
      anchorId: selectedSegmentId,
      groupIds: pairing.selectedSegmentIds,
    }).length,
    level: selection.level,
    canSplit: canCut,
    canMerge: !segmentMerge.merging,
    canDelete: deleteNow !== undefined,
    canTag: projectTags.enabled,
    // Only what the strip's Approve allows: an untouched model reading on a
    // box with no Ground truth, never a copy over corrected text.
    canApprove:
      transcriptionStripView({
        selectedSegment: selectedSegment ?? null,
        selectedTranscriptionLayer: pairing.selectedTranscriptionLayer,
        approvedTextDraft: pairing.approvedTextDraft,
      }).accept?.action === "approve",
    handlers: {
      merge: segmentEdits.mergeSelected,
      split: () => pickDrawMode("cut"),
      delete: () => deleteNow?.(),
      // The structure tag picker in the panel beside the canvas; focusing it
      // opens its list.
      tag: () =>
        window.document
          .querySelector<HTMLInputElement>(
            'input[role="combobox"][aria-label="Segment tag"]',
          )
          ?.focus(),
      approve: () => void pairing.promoteSelectedSegmentToGroundTruth(),
      editPoints: () => {
        if (selectedSegmentId) selection.enterPointLevel(selectedSegmentId);
      },
      doneEditingPoints: selection.leavePointLevel,
    },
  });

  function handleCanvasSettingsChange(next: typeof canvasSettings) {
    setCanvasSettings(next);
    savePageEditorSettings(next);
  }

  function openTranscriptionPdf() {
    setTranscriptionPdfRefreshKey(Date.now());
    setTranscriptionPdfOpen(true);
    setActionsOpen(false);
  }

  function refreshTranscriptionPdf() {
    setTranscriptionPdfRefreshKey(Date.now());
  }

  const statusAlertProps = {
    submissionRefusal,
    saveMessage: layoutMutations.saveMessage,
    transcriptionSaveMessage: pairing.transcriptionSaveMessage,
    ocrMessage: pairing.ocrMessage,
    segmentMessage: layoutMutations.segmentMessage,
    mutationError: layoutMutations.mutationError,
    pairingError,
    layoutError,
    lineError,
    undoOffer: undoOffer.offer
      ? { text: undoOffer.offer.text, onUndo: () => void undoOffer.undo() }
      : null,
  };

  function handleDocumentWorkflowChange(workflow: DocumentWorkflow) {
    setDocument((current) => (current ? { ...current, workflow } : current));
    // Publishing is the one write in this editor that changes what a reader
    // can reach at all, so the local copy above isn't enough: without this,
    // the document list, detail page and public page would keep showing the
    // old status.
    if (projectId && documentId) {
      invalidateAfter.documentUpdated(projectId, documentId);
    }
  }

  const loaded = loadedPage(document, part);
  const canvasHint = canvasHintFor({
    partLoading,
    partIndex,
    processingLabel: runState.processingLabel,
    drawMode: draw.drawMode,
    draftPointCount: draw.draftPolygon.length,
    selectedSegment,
    selectedSegmentNumber,
    pointLevel,
    selectedVertexCount: selection.selectedVertexIndices.length,
    groupSize,
  });

  const preferredModelLayerId =
    pairing.selectedTranscriptionLayer?.kind === "model"
      ? pairing.selectedTranscriptionLayer.id
      : null;

  const selectedTranscribeModel = useMemo(
    () =>
      selectedTranscribeModelId
        ? (transcribeModels.find(
            (model) => model.id === selectedTranscribeModelId,
          ) ?? null)
        : null,
    [transcribeModels, selectedTranscribeModelId],
  );

  const activeModelScript = useMemo(
    () =>
      selectedTranscribeModel
        ? scriptFromModelHint(
            `${selectedTranscribeModel.name} ${selectedTranscribeModel.artifact_ref ?? ""}`,
          )
        : null,
    [selectedTranscribeModel],
  );

  async function handleRectangleDrawn(end: LayoutPoint) {
    if (draw.drawMode === "region") {
      if (!draw.draftStart) return;
      const rectangle = rectanglePoints(draw.draftStart, end);
      draw.resetDrawing();
      pairing.setSelectedSegmentId(null);
      await regions.createRegion(rectangle);
      return;
    }
    await draw.finishRectangle(end, replaceWithManualLine);
  }

  const canvasPaneContent = (page: DocumentPartResponse) => (
    <>
      <PageEditorCanvas
        imageUrl={page.image_url}
        imageAlt={`Page ${partIndex}`}
        imageWidth={page.width ?? 640}
        imageHeight={page.height ?? 900}
        layout={layout}
        lines={lines}
        selectedSegmentId={selectedSegmentId}
        selectedSegmentIds={pairing.selectedSegmentIds}
        pairedSegmentIds={pairedIds}
        mergeBusy={segmentMerge.merging}
        mergeError={segmentMerge.mergeError}
        onMergeSelected={segmentEdits.mergeSelected}
        onClearMergeSelection={() => {
          pairing.setSelectedSegmentIds([]);
          segmentMerge.setMergeError(null);
        }}
        hoveredSegmentId={hoveredSegmentId}
        onHoverSegment={setHoveredSegmentId}
        focusRequest={focusRequest}
        settings={canvasSettings}
        drawingRectangle={draw.drawMode === "rectangle"}
        drawingRegion={draw.drawMode === "region"}
        drawingPolygon={draw.drawMode === "polygon"}
        drawingCut={draw.drawMode === "cut"}
        canCut={canCut}
        onCutDrawn={(points) => {
          draw.setDrawMode("none");
          segmentEdits.cutSelected(points);
        }}
        onBoxSelectSegments={selection.addSegmentsToGroup}
        onBoxSelectVertices={selection.selectVertices}
        onMoveSegments={(ids, delta) =>
          void layoutMutations.moveSegments(ids, delta)
        }
        onEnterPoints={selection.enterPointLevel}
        onTransformed={({ scale }) => {
          zoomLevelRef.current = scale;
        }}
        selectedVertexIndices={selection.selectedVertexIndices}
        draftStart={draw.draftStart}
        draftPolygon={draw.draftPolygon}
        onDraftStart={draw.setDraftStart}
        onRectangleDrawn={handleRectangleDrawn}
        onPolygonPoint={draw.addPolygonPoint}
        onPolygonComplete={completeDraftPolygon}
        onSelectLine={selection.selectLine}
        onSelectSegment={(lineId, additive) => {
          selection.selectSegment(lineId, additive);
          if (lineId && !additive && !canvasSettingsRef.current.sideBySide) {
            handleCanvasSettingsChange({
              ...canvasSettingsRef.current,
              sideBySide: true,
            });
          }
        }}
        selectedRegionId={selectedRegionId}
        onSelectRegion={selection.selectRegion}
        segmentVertexEditEnabled={draw.drawMode === "none" && pointLevel}
        onSelectTool={selection.clearSelection}
        onPickDrawMode={pickDrawMode}
        onContextMenuAt={openContextMenu}
        canDelete={selection.hasSelection}
        onDeleteSelected={
          groupSize >= 2
            ? segmentEdits.deleteSelectedGroup
            : selection.deleteSelection
        }
        onSelectedVerticesChange={selection.setVertexSelection}
        commitSignal={selection.vertexCommitSignal}
        onSegmentPointsChange={layoutMutations.updateSegmentPoints}
      />
      <PageEditorRegionPanel
        regions={layout.blocks}
        selectedRegionId={selectedRegionId}
        selectedSegment={selectedSegment ?? null}
        selectedSegmentNumber={selectedSegmentNumber}
        onRename={(regionId, label) =>
          void regions.renameRegion(regionId, label)
        }
        onDelete={(regionId) => void regions.deleteRegion(regionId)}
        onAssign={(segmentId, regionId) =>
          void regions.assignSegmentToRegion(segmentId, regionId)
        }
        onTagRegion={(regionId, tagId) =>
          void regions.setRegionTag(regionId, tagId)
        }
        onTagSegment={(segmentId, tagId) => void setLineTag(segmentId, tagId)}
        transcribeModels={transcribeModels}
        onSetRegionModel={(regionId, modelId) =>
          void regions.setRegionModel(regionId, modelId)
        }
        onRunRegionOcr={(regionId) => {
          const region = layout.blocks.find((b) => b.id === regionId);
          if (!region) return;
          const regionLineIds = lines
            .filter((line) => line.block_id === regionId)
            .map((line) => line.id);
          void pairing.runRegionOcr(
            region.label?.trim() || "Region",
            regionLineIds,
            region.transcribe_model_id ?? null,
          );
        }}
        selectedRegionLineCount={
          selectedRegionId
            ? lines.filter((line) => line.block_id === selectedRegionId).length
            : undefined
        }
        ocrRunning={ocrRunning}
        onClose={() => setSelectedRegionId(null)}
        error={regions.regionError}
      />
      <PageEditorCanvasHint
        hint={canvasHint}
        processing={Boolean(runState.processingKind)}
      />
      {contextMenu ? (
        <PageEditorContextMenu
          x={contextMenu.x}
          y={contextMenu.y}
          items={contextMenuItems}
          onClose={() => setContextMenu(null)}
        />
      ) : null}
    </>
  );

  const shell = (
    <PageEditorShell
      loading={loading}
      backHref={documentHrefFor(projectId, documentId)}
      unavailableDescription={unavailableDescriptionFor(error, document, part)}
      showStatusAlerts={hasPageEditorStatusAlerts(statusAlertProps)}
      statusAlerts={<PageEditorStatusAlerts {...statusAlertProps} />}
      inferenceBanner={
        <PageEditorInferenceBanner
          hasLocalCapacity={hostPreference.hasLocalCapacity}
          loading={hostPreference.loading}
          settled={hostPreference.settled}
          preferLocalInference={hostPreference.preferLocalInference}
          onRetry={() => void hostPreference.refresh()}
          onUseCloudInstead={preferCloudInferencePermanently}
        />
      }
      toolbar={
        loaded ? (
          <PageEditorToolbar
            projectId={projectId}
            documentId={documentId}
            partId={loaded.part.id}
            document={loaded.document}
            partIndex={partIndex ?? 1}
            pageCount={parts.length}
            hasPreviousPart={pageTurns.hasPreviousPage}
            hasNextPart={pageTurns.hasNextPage}
            onPreviousPart={pageTurns.goToPreviousPage}
            onNextPart={pageTurns.goToNextPage}
            lines={lines}
            pairingProgress={pairingProgress}
            selectedSegmentId={selectedSegmentId}
            textLines={textLines}
            onPairTextLine={pairing.pairTextLine}
            onDocumentWorkflowChange={handleDocumentWorkflowChange}
            actionsOpen={actionsOpen}
            onActionsOpenChange={setActionsOpen}
            segmenting={segmenting}
            ocrRunning={ocrRunning}
            ocrScope={ocrScope}
            transcribeModels={transcribeModels}
            selectedTranscribeModelId={selectedTranscribeModelId}
            onSelectedTranscribeModelIdChange={setSelectedTranscribeModelId}
            segmentModels={segmentModels}
            selectedSegmentModelId={selectedSegmentModelId}
            onSelectedSegmentModelIdChange={setSelectedSegmentModelId}
            onRunAutoSegment={layoutMutations.runAutoSegment}
            onRunSegmentOcr={pairing.runSegmentOcr}
            onRunPageOcr={pairing.runPageOcr}
            transcriptionPdfOpen={transcriptionPdfOpen}
            onOpenTranscriptionPdf={openTranscriptionPdf}
            onCloseTranscriptionPdf={() => setTranscriptionPdfOpen(false)}
            transcriptOpen={canvasSettings.sideBySide}
            onToggleTranscript={() => toggleSideBySideRef.current()}
            segmentHealthOpen={segmentHealthOpen}
            onSegmentHealthOpenChange={setSegmentHealthOpen}
            segmentHealth={segmentHealth}
            settingsOpen={settingsOpen}
            onSettingsOpenChange={setSettingsOpen}
            canvasSettings={canvasSettings}
            onCanvasSettingsChange={handleCanvasSettingsChange}
            preferLocalInference={hostPreference.preferLocalInference}
            onPreferLocalInferenceChange={(preferLocal) =>
              void hostPreference.setPreferLocalInference(preferLocal)
            }
            preferenceSaving={hostPreference.saving}
            hasLocalCapacity={hostPreference.hasLocalCapacity}
            hostPreferenceLoading={hostPreference.loading}
          />
        ) : null
      }
    >
      {loaded && (
        <div
          className="pe-workspace"
          {...scriptFontAttributes(loaded.document.script_fonts)}
        >
          <div className="pe-body">
            <PageEditorPageRailSlot
              parts={parts}
              activePartId={partId}
              onSelectPart={goToPart}
            />
            <div className="pe-canvas-pane">
              {/* Always the split pane, collapsed while the transcript is
                  closed: the canvas stays mounted, so T keeps zoom and pan. */}
              <PageEditorSplitPane
                collapsed={!canvasSettings.sideBySide}
                ratio={canvasSettings.splitRatio}
                onRatioChange={(ratio) =>
                  handleCanvasSettingsChange({
                    ...canvasSettings,
                    splitRatio: ratio,
                  })
                }
                left={canvasPaneContent(loaded.part)}
                right={
                  canvasSettings.sideBySide && (
                    <PageEditorTranscriptEditor
                      lines={lines}
                      regions={layout.blocks}
                      selectedSegmentId={selectedSegmentId}
                      hoveredSegmentId={hoveredSegmentId}
                      preferredLayerId={preferredModelLayerId}
                      transcriptionLayers={transcriptionLayers}
                      selectedTranscriptionLayerId={
                        selectedTranscriptionLayerId
                      }
                      onSelectTranscriptionLayer={(layerId) =>
                        pairing.selectTranscriptionLayer({
                          target: { value: layerId },
                        } as React.ChangeEvent<HTMLSelectElement>)
                      }
                      onRunSegmentOcr={pairing.runSegmentOcr}
                      ocrRunning={ocrRunning}
                      ocrScope={ocrScope}
                      selectedTranscribeModelName={
                        selectedTranscribeModel?.name ?? null
                      }
                      hasTranscribeModel={Boolean(selectedTranscribeModelId)}
                      onApproveLine={(lineId, modelLayerId) =>
                        pairing.approveLinesToGroundTruth([
                          { lineId, modelLayerId },
                        ])
                      }
                      onApproveAll={pairing.approveLinesToGroundTruth}
                      defaultScript={activeModelScript}
                      onSelectSegment={selection.selectSegment}
                      onHoverSegment={setHoveredSegmentId}
                      onFocusSegment={(id) =>
                        setFocusRequest({ segmentId: id, nonce: Date.now() })
                      }
                      onCommitText={(lineId, text, previousText, textTags) => {
                        const target = lines.find((item) => item.id === lineId);
                        const seededFrom =
                          target && !approvedText(target)?.trim()
                            ? modelTranscriptionForLine(
                                target,
                                preferredModelLayerId,
                              )?.transcription_id
                            : undefined;
                        return pairing.commitLineText(
                          lineId,
                          text,
                          previousText,
                          seededFrom,
                          withoutDeletedTags(textTags, projectTags.deleted),
                        );
                      }}
                      onReloadLine={pairing.reloadLineText}
                      onReturnToCanvas={() =>
                        window.document
                          .querySelector<SVGElement>(
                            '.pe-segment-shape[aria-current="true"]',
                          )
                          ?.focus()
                      }
                      takeFocusOnOpen={() => {
                        const focusRow = transcriptFocusOnOpenRef.current;
                        transcriptFocusOnOpenRef.current = false;
                        return focusRow;
                      }}
                      scaleFontToMask={canvasSettings.transcriptFontFromMask}
                      onSplitLine={segmentEdits.splitAtCaret}
                      draftResets={segmentEdits.draftResets}
                      onMoveLine={(lineId, direction) =>
                        void lineReorder.moveLine(lineId, direction)
                      }
                      onMoveLineToIndex={(lineId, targetIndex) =>
                        void lineReorder.moveLineToIndex(lineId, targetIndex)
                      }
                      reorderingLines={lineReorder.reordering}
                      onClose={() =>
                        handleCanvasSettingsChange({
                          ...canvasSettings,
                          sideBySide: false,
                        })
                      }
                    />
                  )
                }
              />
            </div>
            <PageEditorTranscriptionPdfSlot
              open={transcriptionPdfOpen}
              projectId={projectId}
              documentId={documentId}
              partId={partId}
              downloadFilename={`${loaded.document.name.replace(/\s+/g, "_")}_page_${partIndex}_transcription.pdf`}
              refreshKey={transcriptionPdfRefreshKey}
              onClose={() => setTranscriptionPdfOpen(false)}
              onRefresh={refreshTranscriptionPdf}
            />
          </div>

          {selectedLineId && (
            <PageEditorBaselineBar
              onMoveDown={() => layoutMutations.moveSelectedBaseline(5)}
              onSave={() => void layoutMutations.saveSelectedLine()}
              onReset={() => void layoutMutations.resetSelectedLine()}
            />
          )}
        </div>
      )}
    </PageEditorShell>
  );

  // One tag vocabulary for the canvas, the region panel and both text boxes.
  return (
    <TagsContext.Provider value={projectTags}>
      {shell}
      <PageEditorShortcutSheet
        open={shortcutSheet.open}
        onClose={() => shortcutSheet.setOpen(false)}
      />
    </TagsContext.Provider>
  );
}
