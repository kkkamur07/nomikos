import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ProjectTag } from "./hooks/useTags";
import { PageEditorTagPicker } from "./PageEditorTagPicker";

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

const TAGS = [
  tag("t-par", "paragraph", "paragraph"),
  tag("t-head", "heading", "heading"),
  tag("t-marg", "marginalia", "marginalia"),
  tag("t-page", "page-number", "page number"),
];

type Props = Parameters<typeof PageEditorTagPicker>[0];

function renderPicker(overrides: Partial<Props> = {}) {
  const props: Props = {
    kind: "structure",
    tags: TAGS,
    value: null,
    onSelect: vi.fn(),
    onCreate: vi.fn(async () => null),
    ariaLabel: "Region tag",
    ...overrides,
  };
  render(<PageEditorTagPicker {...props} />);
  return { props, input: screen.getByRole("combobox", { name: "Region tag" }) };
}

function optionNames(): string[] {
  return screen
    .queryAllByRole("option")
    .map((option) => option.textContent ?? "");
}

describe("PageEditorTagPicker", () => {
  it("filters the options as the name is typed", () => {
    const { input } = renderPicker();
    fireEvent.focus(input);
    expect(optionNames()).toEqual([
      "paragraph",
      "heading",
      "marginalia",
      "page number",
    ]);
    fireEvent.change(input, { target: { value: "mar" } });
    expect(optionNames()).toEqual(["marginalia", "Create “mar”"]);
    expect(input).toHaveAttribute("aria-expanded", "true");
    expect(input.getAttribute("aria-activedescendant")).toBe(
      screen.getAllByRole("option")[0].id,
    );
  });

  it("selects the active option with Enter, moved by the arrow keys", () => {
    const { input, props } = renderPicker();
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "a" } });
    // Every tag holds an "a"; the first is active, ArrowDown moves on.
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(props.onSelect).toHaveBeenCalledWith("t-head");
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("puts the exact match first and picks it instead of creating", () => {
    const { input, props } = renderPicker();
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "Page_Number" } });
    expect(optionNames()).toEqual(["page number"]);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(props.onSelect).toHaveBeenCalledWith("t-page");
    expect(props.onCreate).not.toHaveBeenCalled();
  });

  it("creates the tag a new name canonicalizes to with Enter", async () => {
    const created = tag("t-run", "running-title", "Running Title");
    const onCreate = vi.fn(async () => created);
    const { input, props } = renderPicker({ onCreate });
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "  Running Title " } });
    expect(optionNames()).toEqual(["Create “Running Title”"]);
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(props.onSelect).toHaveBeenCalledWith("t-run"));
    expect(onCreate).toHaveBeenCalledWith("structure", "Running Title");
  });

  it("offers no create option for a reserved or empty key", () => {
    const { input } = renderPicker();
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "Structure" } });
    expect(optionNames()).toEqual([]);
    fireEvent.change(input, { target: { value: " -_ " } });
    expect(optionNames()).toEqual([]);
  });

  it("closes with Escape and tells the owner", () => {
    const onDismiss = vi.fn();
    const { input, props } = renderPicker({ onDismiss });
    fireEvent.focus(input);
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(onDismiss).toHaveBeenCalledTimes(1);
    expect(props.onSelect).not.toHaveBeenCalled();
  });

  it("shows the set tag and clears it with the No tag option", () => {
    const { input, props } = renderPicker({ value: "t-head" });
    expect(input).toHaveValue("heading");
    fireEvent.focus(input);
    expect(optionNames().at(-1)).toBe("No tag");
    fireEvent.click(screen.getByRole("option", { name: "No tag" }));
    expect(props.onSelect).toHaveBeenCalledWith(null);
  });

  it("starts a rename with F2 on the active row, and leaves Enter to choose", async () => {
    const onRename = vi.fn(async () => undefined);
    const onDelete = vi.fn(async () => undefined);
    const { input, props } = renderPicker({ onRename, onDelete });
    fireEvent.focus(input);
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "F2" });
    const rename = screen.getByRole("textbox", {
      name: "New name for paragraph",
    });
    expect(rename).toHaveFocus();
    fireEvent.change(rename, { target: { value: "Body" } });
    fireEvent.keyDown(rename, { key: "Enter" });
    await waitFor(() => expect(onRename).toHaveBeenCalledWith("t-par", "Body"));
    expect(props.onSelect).not.toHaveBeenCalled();
    await waitFor(() => expect(input).toHaveFocus());
    // Back in the plain list, Enter selects as before.
    fireEvent.keyDown(input, { key: "Enter" });
    expect(props.onSelect).toHaveBeenCalledWith("t-par");
  });

  it("deletes the active row only with keys that would not edit the filter", () => {
    const onRename = vi.fn(async () => undefined);
    const onDelete = vi.fn(async () => undefined);
    const { input } = renderPicker({ onRename, onDelete });
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "head" } });
    const field = input as HTMLInputElement;
    // Plain Backspace edits the query.
    field.setSelectionRange(4, 4);
    fireEvent.keyDown(input, { key: "Backspace" });
    // Cmd+Backspace with text to its left edits the query too.
    fireEvent.keyDown(input, { key: "Backspace", metaKey: true });
    expect(onDelete).not.toHaveBeenCalled();
    // Delete at the end of the query deletes the active tag.
    fireEvent.keyDown(input, { key: "Delete" });
    expect(onDelete).toHaveBeenCalledWith("t-head", undefined);
  });

  it("deletes with Ctrl+Backspace when the caret is at the start", () => {
    const onDelete = vi.fn(async () => undefined);
    const { input } = renderPicker({ onRename: vi.fn(), onDelete });
    fireEvent.focus(input);
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "Backspace", ctrlKey: true });
    expect(onDelete).toHaveBeenCalledWith("t-par", undefined);
  });

  it("shows no row controls without rename and delete handlers", () => {
    const { input } = renderPicker();
    fireEvent.focus(input);
    expect(screen.queryByRole("button", { name: /Rename|Delete/ })).toBeNull();
  });
});
