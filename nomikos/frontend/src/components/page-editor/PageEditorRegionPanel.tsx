import { useEffect, useRef, useState, type CSSProperties } from "react";

import type { InferenceModelResponse } from "../../api/client";
import { normalizedShortcutKey } from "../../hooks/useKeyboardShortcuts";
import {
  lineTextHasNothingToRedo,
  lineTextHasNoTypingToUndo,
  markLineTextBaseline,
} from "./lineTextUndo";
import { PageEditorTagPicker } from "./PageEditorTagPicker";
import { regionName, regionsInOrder, type Region } from "./regions";
import { useTagsContext } from "./tagsContext";

/**
 * The region controls over the canvas (ADR 0011).
 *
 * A selected region gets its label and a delete; a selected Segment on a
 * Page that has regions gets the region it belongs to. One small panel in a
 * fixed corner rather than a menu per shape, so it reads the same in the
 * side-by-side layout, where the Segment strip is hidden, as in the strip
 * layout. With project tags loaded, the region and the Segment each get a
 * compact structure tag picker too.
 */

type PageEditorRegionPanelProps = {
  regions: Region[];
  selectedRegionId: string | null;
  /** The selected Segment, when no region is selected. */
  selectedSegment: {
    id: string;
    block_id?: string | null;
    tag_id?: string | null;
  } | null;
  selectedSegmentNumber: number | null;
  onRename: (regionId: string, label: string) => void;
  onDelete: (regionId: string) => void;
  onAssign: (segmentId: string, regionId: string | null) => void;
  /** Sets or clears (null) a region's structure tag. */
  onTagRegion?: (regionId: string, tagId: string | null) => void;
  /** Sets or clears (null) a Segment's structure tag. */
  onTagSegment?: (segmentId: string, tagId: string | null) => void;
  /** Available transcription models for per-region overrides. */
  transcribeModels?: InferenceModelResponse[];
  /** Sets or clears (null) a region's transcription model override. */
  onSetRegionModel?: (regionId: string, modelId: string | null) => void;
  /** Runs transcription for all lines assigned to the selected region. */
  onRunRegionOcr?: (regionId: string) => void;
  /** Number of segments currently assigned to the selected region. */
  selectedRegionLineCount?: number;
  /** True while an OCR job is running. */
  ocrRunning?: boolean;
  onClose: () => void;
  error: string | null;
};

const PANEL_STYLE: CSSProperties = {
  position: "absolute",
  top: 12,
  left: 12,
  zIndex: 6,
  display: "flex",
  flexDirection: "column",
  gap: 8,
  width: 240,
  padding: "10px 12px",
  background: "rgba(255, 255, 255, 0.96)",
  border: "1px solid var(--border, #ebe8e3)",
  borderRadius: "var(--radius, 6px)",
  boxShadow: "0 4px 16px rgba(0, 0, 0, 0.12)",
  fontSize: "0.8125rem",
  color: "var(--text, #1a1a1a)",
};

const ROW_STYLE: CSSProperties = {
  display: "flex",
  alignItems: "center",
  justifyContent: "space-between",
  gap: 8,
};

const INPUT_STYLE: CSSProperties = {
  width: "100%",
  padding: "5px 8px",
  border: "1px solid var(--border, #ebe8e3)",
  borderRadius: "var(--radius-sm, 4px)",
  font: "inherit",
};

function RegionLabelInput({
  region,
  onRename,
  onDone,
}: {
  region: Region;
  onRename: (regionId: string, label: string) => void;
  /** Enter after the label moves on (to the tag picker). */
  onDone?: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState(region.label ?? "");
  useEffect(() => {
    const next = region.label ?? "";
    setDraft(next);
    markLineTextBaseline(inputRef.current, next);
  }, [region.id, region.label]);
  const commit = () => onRename(region.id, draft);
  return (
    <input
      ref={inputRef}
      type="text"
      aria-label="Region label"
      placeholder="Folio label, e.g. 4v"
      maxLength={64}
      value={draft}
      autoFocus
      style={INPUT_STYLE}
      onChange={(event) => setDraft(event.target.value)}
      onFocus={(event) => markLineTextBaseline(event.currentTarget)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit();
          onDone?.();
        }
        // Let Cmd/Ctrl+Z and Redo bubble to the page undo stack when the label
        // box has no typing of its own to undo/redo (e.g. right after drawing a
        // region, when autoFocus lands here).
        const mod = (event.ctrlKey || event.metaKey) && !event.altKey;
        if (mod) {
          const key = normalizedShortcutKey(event.nativeEvent);
          const isUndo = key === "z" && !event.shiftKey;
          const isRedo =
            (key === "z" && event.shiftKey) || (key === "y" && !event.shiftKey);
          if (
            (isUndo && lineTextHasNoTypingToUndo(event.currentTarget)) ||
            (isRedo && lineTextHasNothingToRedo(event.currentTarget))
          ) {
            return;
          }
        }
        // Esc belongs to the editor (deselect); keep typing keys local.
        if (event.key !== "Escape") event.stopPropagation();
      }}
    />
  );
}

export function PageEditorRegionPanel({
  regions,
  selectedRegionId,
  selectedSegment,
  selectedSegmentNumber,
  onRename,
  onDelete,
  onAssign,
  onTagRegion,
  onTagSegment,
  transcribeModels = [],
  onSetRegionModel,
  onRunRegionOcr,
  selectedRegionLineCount,
  ocrRunning = false,
  onClose,
  error,
}: PageEditorRegionPanelProps) {
  const region = regions.find((candidate) => candidate.id === selectedRegionId);
  const ordered = regionsInOrder(regions);
  const tags = useTagsContext();
  const regionTagRef = useRef<HTMLInputElement>(null);
  const tagRegion = tags.enabled ? onTagRegion : undefined;
  const tagSegment = tags.enabled ? onTagSegment : undefined;

  if (region) {
    return (
      <section
        style={PANEL_STYLE}
        aria-label="Selected region"
        className="pe-region-panel"
      >
        <div style={ROW_STYLE}>
          <strong>{regionName(region, regions)}</strong>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onClose}
            aria-label="Close region panel"
          >
            ×
          </button>
        </div>
        <div style={ROW_STYLE}>
          <RegionLabelInput
            region={region}
            onRename={onRename}
            onDone={tagRegion ? () => regionTagRef.current?.focus() : undefined}
          />
          {tagRegion ? (
            <PageEditorTagPicker
              kind="structure"
              tags={tags.structure}
              value={region.tag_id ?? null}
              onSelect={(tagId) => tagRegion(region.id, tagId)}
              onCreate={tags.ensureTag}
              onRename={tags.renameTag}
              onDelete={tags.deleteTag}
              ariaLabel="Region tag"
              inputRef={regionTagRef}
              style={{ width: "7rem", flexShrink: 0 }}
            />
          ) : null}
        </div>
        {onSetRegionModel ? (
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span>Transcription model</span>
            <select
              aria-label="Region transcription model"
              value={region.transcribe_model_id ?? ""}
              style={INPUT_STYLE}
              onChange={(event) =>
                onSetRegionModel(region.id, event.target.value || null)
              }
              onKeyDown={(event) => {
                if (event.key !== "Escape") event.stopPropagation();
              }}
            >
              <option value="">Default (page/project)</option>
              {region.transcribe_model_id &&
              !transcribeModels.some(
                (model) => model.id === region.transcribe_model_id,
              ) ? (
                <option value={region.transcribe_model_id}>
                  Assigned model
                </option>
              ) : null}
              {transcribeModels.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {onRunRegionOcr ? (
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            disabled={ocrRunning || selectedRegionLineCount === 0}
            title={
              selectedRegionLineCount === 0
                ? "Assign segments to this region first"
                : "Run transcription on segments in this region"
            }
            onClick={() => onRunRegionOcr(region.id)}
          >
            {ocrRunning ? "Transcribing…" : "Transcribe region"}
          </button>
        ) : null}
        <button
          type="button"
          className="btn btn--danger-ghost btn--sm"
          onClick={() => onDelete(region.id)}
        >
          Delete region
        </button>
        {error ? <p role="alert">{error}</p> : null}
      </section>
    );
  }

  const segmentTagRow =
    selectedSegment && tagSegment ? (
      <div style={ROW_STYLE}>
        <span>
          {regions.length > 0
            ? "Tag"
            : `Segment${selectedSegmentNumber !== null ? ` ${selectedSegmentNumber}` : ""}`}
        </span>
        <PageEditorTagPicker
          kind="structure"
          tags={tags.structure}
          value={selectedSegment.tag_id ?? null}
          onSelect={(tagId) => tagSegment(selectedSegment.id, tagId)}
          onCreate={tags.ensureTag}
          onRename={tags.renameTag}
          onDelete={tags.deleteTag}
          ariaLabel="Segment tag"
          style={{ width: "9rem" }}
        />
      </div>
    ) : null;

  if (selectedSegment && regions.length === 0 && segmentTagRow) {
    return (
      <section
        style={PANEL_STYLE}
        aria-label="Segment tag"
        className="pe-region-panel"
      >
        {segmentTagRow}
        {error ? <p role="alert">{error}</p> : null}
      </section>
    );
  }

  if (selectedSegment && regions.length > 0) {
    const current = ordered.some(
      (candidate) => candidate.id === selectedSegment.block_id,
    )
      ? (selectedSegment.block_id ?? "")
      : "";
    return (
      <section
        style={PANEL_STYLE}
        aria-label="Segment region"
        className="pe-region-panel"
      >
        <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <span>
            Assign segment
            {selectedSegmentNumber !== null
              ? ` ${selectedSegmentNumber}`
              : ""}{" "}
            to region
          </span>
          <select
            aria-label="Assign to region"
            value={current}
            style={INPUT_STYLE}
            onChange={(event) =>
              onAssign(selectedSegment.id, event.target.value || null)
            }
          >
            {ordered.map((candidate) => (
              <option key={candidate.id} value={candidate.id}>
                {regionName(candidate, regions)}
              </option>
            ))}
            <option value="">No region</option>
          </select>
        </label>
        {segmentTagRow}
        {error ? <p role="alert">{error}</p> : null}
      </section>
    );
  }

  return null;
}
