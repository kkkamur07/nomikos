import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { InferenceModelResponse } from "../../api/client";
import { PageEditorRegionPanel } from "./PageEditorRegionPanel";

const MODELS: InferenceModelResponse[] = [
  {
    id: "m-syriac",
    name: "Syriac V2",
    provider: "calamari",
    task: "transcribe",
    artifact_ref: "registry://syriac-v2?tag=stable",
    default_params: {},
    created_at: "2026-12-01T00:00:00Z",
  },
  {
    id: "m-greek",
    name: "Greek V2",
    provider: "calamari",
    task: "transcribe",
    artifact_ref: "registry://greek-v2?tag=stable",
    default_params: {},
    created_at: "2026-12-01T00:00:00Z",
  },
];

type Props = Parameters<typeof PageEditorRegionPanel>[0];

function renderPanel(overrides: Partial<Props>) {
  const props: Props = {
    regions: [
      { id: "r1", box: [], order: 0, label: "4v", transcribe_model_id: null },
    ],
    selectedRegionId: "r1",
    selectedSegment: null,
    selectedSegmentNumber: null,
    onRename: vi.fn(),
    onDelete: vi.fn(),
    onAssign: vi.fn(),
    transcribeModels: MODELS,
    onSetRegionModel: vi.fn(),
    onClose: vi.fn(),
    error: null,
    ...overrides,
  };
  render(<PageEditorRegionPanel {...props} />);
  return props;
}

describe("PageEditorRegionPanel model override", () => {
  it("shows Default (page/project) and lets the researcher pick or clear a region model", () => {
    const props = renderPanel({});
    const select = screen.getByLabelText("Region transcription model");
    expect(select).toHaveValue("");
    expect(
      screen.getByRole("option", { name: "Default (page/project)" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("option", { name: "Syriac V2" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("option", { name: "Greek V2" }),
    ).toBeInTheDocument();

    fireEvent.change(select, { target: { value: "m-greek" } });
    expect(props.onSetRegionModel).toHaveBeenCalledWith("r1", "m-greek");

    fireEvent.change(select, { target: { value: "" } });
    expect(props.onSetRegionModel).toHaveBeenCalledWith("r1", null);
  });

  it("reflects the region's assigned transcribe_model_id", () => {
    renderPanel({
      regions: [
        {
          id: "r1",
          box: [],
          order: 0,
          label: "4v",
          transcribe_model_id: "m-syriac",
        },
      ],
    });
    expect(screen.getByLabelText("Region transcription model")).toHaveValue(
      "m-syriac",
    );
  });

  it("preserves an assigned model id that is not in the loaded catalog", () => {
    const props = renderPanel({
      regions: [
        {
          id: "r1",
          box: [],
          order: 0,
          label: "4v",
          transcribe_model_id: "m-archived",
        },
      ],
    });
    const select = screen.getByLabelText("Region transcription model");
    expect(select).toHaveValue("m-archived");
    expect(
      screen.getByRole("option", { name: "Assigned model" }),
    ).toBeInTheDocument();

    fireEvent.change(select, { target: { value: "" } });
    expect(props.onSetRegionModel).toHaveBeenCalledWith("r1", null);
  });

  it("omits the model dropdown when onSetRegionModel is not provided", () => {
    renderPanel({ onSetRegionModel: undefined });
    expect(screen.queryByLabelText("Region transcription model")).toBeNull();
  });
});
