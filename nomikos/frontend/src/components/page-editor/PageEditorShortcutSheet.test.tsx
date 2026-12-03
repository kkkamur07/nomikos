import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  PageEditorShortcutSheet,
  useShortcutSheet,
} from "./PageEditorShortcutSheet";

function Harness({ isMac = false }: { isMac?: boolean }) {
  const sheet = useShortcutSheet();
  return (
    <div>
      <button type="button">Before</button>
      <textarea aria-label="Notes" />
      <PageEditorShortcutSheet
        open={sheet.open}
        onClose={() => sheet.setOpen(false)}
        isMac={isMac}
      />
    </div>
  );
}

function pressQuestionMark(target: Element | Window = window) {
  fireEvent.keyDown(target, { key: "?" });
}

describe("PageEditorShortcutSheet", () => {
  it("renders nothing while closed", () => {
    render(<Harness />);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("renders groups and mac chords", () => {
    render(<Harness isMac />);
    pressQuestionMark();
    const dialog = screen.getByRole("dialog", { name: "Keyboard shortcuts" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(screen.getByText("Selection")).toBeTruthy();
    expect(screen.getByText("Navigation")).toBeTruthy();
    expect(screen.getByText("⌘⇧Z").tagName).toBe("KBD");
  });

  it("renders non-mac chords", () => {
    render(<Harness />);
    pressQuestionMark();
    expect(screen.getByText("Ctrl+Shift+Z").tagName).toBe("KBD");
  });

  it("opens on ? and ignores ? typed in a textarea", () => {
    render(<Harness />);
    pressQuestionMark(screen.getByLabelText("Notes"));
    expect(screen.queryByRole("dialog")).toBeNull();
    pressQuestionMark(document.body);
    expect(screen.getByRole("dialog")).toBeTruthy();
  });

  it("closes on Esc", () => {
    render(<Harness />);
    pressQuestionMark();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("closes on an overlay click but not a panel click", () => {
    const { container } = render(<Harness />);
    pressQuestionMark();
    fireEvent.click(screen.getByRole("dialog"));
    expect(screen.getByRole("dialog")).toBeTruthy();
    fireEvent.click(container.querySelector(".pe-sheet-overlay")!);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("closes when ? is pressed again", () => {
    render(<Harness />);
    pressQuestionMark();
    expect(screen.getByRole("dialog")).toBeTruthy();
    pressQuestionMark();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("traps focus and returns it to the previous element", () => {
    render(<Harness />);
    const before = screen.getByRole("button", { name: "Before" });
    before.focus();
    pressQuestionMark();
    const close = screen.getByRole("button", { name: "Close" });
    expect(document.activeElement).toBe(close);
    fireEvent.keyDown(document.activeElement!, { key: "Tab" });
    expect(document.activeElement).toBe(close);
    fireEvent.keyDown(document.activeElement!, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(close);
    act(() => {
      fireEvent.click(close);
    });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(before);
  });
});
