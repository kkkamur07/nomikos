import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { NO_TAGS, type ProjectTag, type TagsState } from "./hooks/useTags";
import { PageEditorRegionPanel } from "./PageEditorRegionPanel";
import { TagsContext } from "./tagsContext";

const HEADING: ProjectTag = {
  id: "t-head",
  project_id: "p1",
  kind: "structure",
  key: "heading",
  name: "heading",
  color: null,
  created_at: "2026-12-02T00:00:00Z",
};

const TAGS: TagsState = {
  ...NO_TAGS,
  enabled: true,
  structure: [HEADING],
  text: [],
  byId: new Map([[HEADING.id, HEADING]]),
  ensureTag: async () => HEADING,
};

type Props = Parameters<typeof PageEditorRegionPanel>[0];

function renderPanel(overrides: Partial<Props>) {
  const props: Props = {
    regions: [],
    selectedRegionId: null,
    selectedSegment: null,
    selectedSegmentNumber: null,
    onRename: vi.fn(),
    onDelete: vi.fn(),
    onAssign: vi.fn(),
    onTagRegion: vi.fn(),
    onTagSegment: vi.fn(),
    onClose: vi.fn(),
    error: null,
    ...overrides,
  };
  render(
    <TagsContext.Provider value={TAGS}>
      <PageEditorRegionPanel {...props} />
    </TagsContext.Provider>,
  );
  return props;
}

describe("PageEditorRegionPanel tags", () => {
  it("moves from a new region's label to its tag picker with Enter", () => {
    const props = renderPanel({
      regions: [{ id: "r1", box: [], order: 0, label: null }],
      selectedRegionId: "r1",
    });
    const label = screen.getByLabelText("Region label");
    expect(label).toHaveFocus();
    fireEvent.change(label, { target: { value: "4v" } });
    fireEvent.keyDown(label, { key: "Enter" });
    expect(props.onRename).toHaveBeenCalledWith("r1", "4v");
    const picker = screen.getByRole("combobox", { name: "Region tag" });
    expect(picker).toHaveFocus();
    fireEvent.keyDown(picker, { key: "ArrowDown" });
    fireEvent.keyDown(picker, { key: "Enter" });
    expect(props.onTagRegion).toHaveBeenCalledWith("r1", "t-head");
  });

  it("tags the selected segment on a page without regions", () => {
    const props = renderPanel({
      selectedSegment: { id: "line-a", block_id: null, tag_id: "t-head" },
      selectedSegmentNumber: 3,
    });
    const picker = screen.getByRole("combobox", { name: "Segment tag" });
    expect(picker).toHaveValue("heading");
    fireEvent.focus(picker);
    fireEvent.click(screen.getByRole("option", { name: "No tag" }));
    expect(props.onTagSegment).toHaveBeenCalledWith("line-a", null);
  });

  it("shows no segment panel without tags or regions", () => {
    render(
      <PageEditorRegionPanel
        regions={[]}
        selectedRegionId={null}
        selectedSegment={{ id: "line-a" }}
        selectedSegmentNumber={1}
        onRename={vi.fn()}
        onDelete={vi.fn()}
        onAssign={vi.fn()}
        onClose={vi.fn()}
        error={null}
      />,
    );
    expect(screen.queryByRole("combobox")).toBeNull();
  });
});

describe("RegionLayer tag label", () => {
  it("draws a tagged region's tag name, and nothing for an untagged one", async () => {
    const { RegionLayer } = await import("./CanvasLayers");
    const box = {
      points: [
        [10, 20],
        [110, 20],
        [110, 120],
        [10, 120],
      ] as [number, number][],
    };
    render(
      <TagsContext.Provider value={TAGS}>
        <svg>
          <RegionLayer
            blocks={[
              { id: "r1", box, order: 0, label: null, tag_id: "t-head" },
              { id: "r2", box, order: 1, label: null, tag_id: null },
            ]}
            selectedRegionId={null}
            selectable
            panOverride={false}
            canvasMax={1000}
            stroke={(base) => base}
          />
        </svg>
      </TagsContext.Provider>,
    );
    const labels = screen.getAllByTestId("region-tag-label");
    expect(labels.map((label) => label.textContent)).toEqual(["heading"]);
  });
});
