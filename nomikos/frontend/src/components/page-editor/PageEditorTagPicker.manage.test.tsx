import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { LineResponse, PartLayoutResponse } from "../../api/client";
import { ApiError } from "../../api/errors";
import { RegionLayer } from "./CanvasLayers";
import {
  layoutWithoutTag,
  linesWithoutTag,
  useTags,
  withoutDeletedTags,
  type ProjectTag,
} from "./hooks/useTags";
import { PageEditorRegionPanel } from "./PageEditorRegionPanel";
import { TagsContext } from "./tagsContext";

const api = vi.hoisted(() => ({
  listProjectTags: vi.fn(),
  createProjectTag: vi.fn(),
  patchProjectTag: vi.fn(),
  deleteProjectTag: vi.fn(),
}));

vi.mock("../../api/client", () => ({ api }));

function tag(id: string, key: string, name: string): ProjectTag {
  return {
    id,
    project_id: "p1",
    kind: "structure",
    key,
    name,
    color: null,
    created_at: "2026-12-02T00:00:00Z",
  };
}

const HEADING = tag("t-head", "heading", "heading");
const MARGIN = tag("t-marg", "marginalia", "marginalia");

const BOX = {
  points: [
    [10, 20],
    [110, 20],
    [110, 120],
    [10, 120],
  ] as [number, number][],
};

/** The real tags hook feeding two consumers: the segment picker and a region label. */
function Editor() {
  const tags = useTags("p1");
  return (
    <TagsContext.Provider value={tags}>
      <PageEditorRegionPanel
        regions={[]}
        selectedRegionId={null}
        selectedSegment={{ id: "line-a", block_id: null, tag_id: "t-head" }}
        selectedSegmentNumber={1}
        onRename={vi.fn()}
        onDelete={vi.fn()}
        onAssign={vi.fn()}
        onTagSegment={vi.fn()}
        onClose={vi.fn()}
        error={null}
      />
      <svg>
        <RegionLayer
          blocks={[
            { id: "r1", box: BOX, order: 0, label: null, tag_id: "t-head" },
          ]}
          selectedRegionId={null}
          selectable
          panOverride={false}
          canvasMax={1000}
          stroke={(base) => base}
        />
      </svg>
    </TagsContext.Provider>
  );
}

async function openPicker() {
  render(<Editor />);
  await waitFor(() =>
    expect(screen.getByTestId("region-tag-label")).toHaveTextContent("heading"),
  );
  const picker = screen.getByRole("combobox", { name: "Segment tag" });
  act(() => picker.focus());
  expect(screen.getByRole("listbox")).toBeInTheDocument();
  return picker;
}

function optionNames(): string[] {
  return screen
    .queryAllByRole("option")
    .map(
      (option) =>
        option.firstElementChild?.nextElementSibling?.textContent ?? "",
    );
}

function inUse(count: number): ApiError {
  return new ApiError("Tag is in use", 409, null, {
    code: "TAG_IN_USE",
    message: "Tag is in use",
    usage_count: count,
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  api.listProjectTags.mockResolvedValue([HEADING, MARGIN]);
});

describe("tag picker rename", () => {
  it("renames in place and every consumer shows the new name", async () => {
    api.patchProjectTag.mockResolvedValue({ ...HEADING, name: "Title" });
    const picker = await openPicker();
    fireEvent.click(screen.getByRole("button", { name: "Rename heading" }));
    const rename = screen.getByRole("textbox", {
      name: "New name for heading",
    });
    expect(rename).toHaveFocus();
    // Focus moving into the row keeps the list open.
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    expect(rename).toHaveValue("heading");
    fireEvent.change(rename, { target: { value: "Title" } });
    fireEvent.keyDown(rename, { key: "Enter" });

    await waitFor(() =>
      expect(screen.getByTestId("region-tag-label")).toHaveTextContent("Title"),
    );
    expect(api.patchProjectTag).toHaveBeenCalledWith("p1", "t-head", {
      name: "Title",
    });
    expect(optionNames()).toContain("Title");
    expect(picker).toHaveFocus();
    act(() => picker.blur());
    expect(picker).toHaveValue("Title");
  });

  it("shows the server's refusal in the row and keeps the input open", async () => {
    api.patchProjectTag.mockRejectedValue(
      new ApiError("Another tag of this kind already has that name", 409),
    );
    const picker = await openPicker();
    fireEvent.keyDown(picker, { key: "ArrowDown" });
    fireEvent.keyDown(picker, { key: "ArrowUp" });
    fireEvent.keyDown(picker, { key: "F2" });
    const rename = screen.getByRole("textbox", {
      name: "New name for heading",
    });
    fireEvent.change(rename, { target: { value: "Marginalia" } });
    fireEvent.keyDown(rename, { key: "Enter" });

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Another tag of this kind already has that name",
    );
    expect(
      screen.getByRole("textbox", { name: "New name for heading" }),
    ).toHaveValue("Marginalia");
    expect(screen.getByTestId("region-tag-label")).toHaveTextContent("heading");
  });

  it("cancels with Escape without saving", async () => {
    await openPicker();
    fireEvent.click(screen.getByRole("button", { name: "Rename heading" }));
    const rename = screen.getByRole("textbox", {
      name: "New name for heading",
    });
    fireEvent.keyDown(rename, { key: "Escape" });
    expect(screen.queryByRole("textbox", { name: /New name/ })).toBeNull();
    expect(optionNames()).toEqual(["heading", "marginalia", ""]);
    expect(api.patchProjectTag).not.toHaveBeenCalled();
  });
});

describe("tag picker delete", () => {
  it("removes an unused tag at once", async () => {
    api.deleteProjectTag.mockResolvedValue(undefined);
    await openPicker();
    fireEvent.click(screen.getByRole("button", { name: "Delete marginalia" }));
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Delete marginalia" }),
      ).toBeNull(),
    );
    expect(api.deleteProjectTag).toHaveBeenCalledWith("p1", "t-marg", false);
    expect(optionNames()).toEqual(["heading", ""]);
  });

  it("asks before removing a tag in use everywhere, and the label goes", async () => {
    api.deleteProjectTag
      .mockRejectedValueOnce(inUse(3))
      .mockResolvedValueOnce(undefined);
    const picker = await openPicker();
    fireEvent.click(screen.getByRole("button", { name: "Delete heading" }));

    expect(
      await screen.findByText("Used on 3 items. Remove everywhere?"),
    ).toBeInTheDocument();
    const remove = screen.getByRole("button", { name: "Remove" });
    expect(remove).toHaveFocus();
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    fireEvent.click(remove);

    await waitFor(() =>
      expect(screen.queryByTestId("region-tag-label")).toBeNull(),
    );
    expect(api.deleteProjectTag).toHaveBeenNthCalledWith(
      1,
      "p1",
      "t-head",
      false,
    );
    expect(api.deleteProjectTag).toHaveBeenNthCalledWith(
      2,
      "p1",
      "t-head",
      true,
    );
    expect(optionNames()).toEqual(["marginalia", ""]);
    expect(picker).toHaveFocus();
    act(() => picker.blur());
    // The segment's tag id is now unknown: the picker shows no name.
    expect(picker).toHaveValue("");
  });

  it("restores the row with Cancel, and with Escape", async () => {
    api.deleteProjectTag.mockRejectedValue(inUse(1));
    await openPicker();
    fireEvent.click(screen.getByRole("button", { name: "Delete heading" }));
    expect(
      await screen.findByText("Used on 1 item. Remove everywhere?"),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(
      screen.getByRole("button", { name: "Delete heading" }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Delete heading" }));
    const remove = await screen.findByRole("button", { name: "Remove" });
    fireEvent.keyDown(remove, { key: "Escape" });
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull();
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    expect(api.deleteProjectTag).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("region-tag-label")).toHaveTextContent("heading");
  });
});

describe("clearing a deleted tag from local state", () => {
  const line = {
    id: "line-a",
    tag_id: "t-head",
    line_transcriptions: [
      {
        id: "gt",
        transcription_id: "layer",
        transcription_kind: "ground_truth",
        text: "abc",
        confidence: null,
        text_tags: [
          { tag_id: "t-head", offset: 0, length: 1 },
          { tag_id: "t-other", offset: 1, length: 1 },
        ],
      },
    ],
  } as unknown as LineResponse;

  it("clears line tags and spans, and leaves untouched lines as they were", () => {
    const untouched = {
      ...line,
      id: "line-b",
      tag_id: null,
      line_transcriptions: [],
    };
    const lines = linesWithoutTag([line, untouched], "t-head");
    expect(lines[0].tag_id).toBeNull();
    expect(lines[0].line_transcriptions[0].text_tags).toEqual([
      { tag_id: "t-other", offset: 1, length: 1 },
    ]);
    expect(lines[1]).toBe(untouched);
    const same = [untouched];
    expect(linesWithoutTag(same, "t-head")).toBe(same);
  });

  it("clears region tags", () => {
    const layout = {
      blocks: [
        { id: "r1", box: BOX, order: 0, tag_id: "t-head" },
        { id: "r2", box: BOX, order: 1, tag_id: "t-marg" },
      ],
      lines: [],
    } as unknown as PartLayoutResponse;
    const cleared = layoutWithoutTag(layout, "t-head");
    expect(cleared.blocks.map((block) => block.tag_id)).toEqual([
      null,
      "t-marg",
    ]);
    expect(layoutWithoutTag(cleared, "t-head")).toBe(cleared);
  });

  it("drops spans naming a deleted tag before a save", () => {
    const spans = [
      { tag_id: "t-head", offset: 0, length: 1 },
      { tag_id: "t-other", offset: 1, length: 1 },
    ];
    expect(withoutDeletedTags(spans, new Set(["t-head"]))).toEqual([spans[1]]);
    expect(withoutDeletedTags(spans, new Set())).toBe(spans);
    expect(withoutDeletedTags(undefined, new Set(["t-head"]))).toBeUndefined();
  });
});
