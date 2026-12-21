import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import {
  LineReorderControls,
  lineReorderDirectionFromKey,
} from "./LineReorderControls";

describe("LineReorderControls", () => {
  it("disables Move Up on the first line and Move Down on the last line", () => {
    const onMove = vi.fn();
    const { rerender } = render(
      <LineReorderControls
        lineId="line-1"
        index={0}
        total={3}
        onMove={onMove}
      />,
    );

    const up = screen.getByRole("button", { name: "Move line 1 up" });
    const down = screen.getByRole("button", { name: "Move line 1 down" });
    expect(up).toBeDisabled();
    expect(down).not.toBeDisabled();

    fireEvent.click(down);
    expect(onMove).toHaveBeenCalledWith("line-1", "down");

    rerender(
      <LineReorderControls
        lineId="line-3"
        index={2}
        total={3}
        onMove={onMove}
      />,
    );
    expect(
      screen.getByRole("button", { name: "Move line 3 up" }),
    ).not.toBeDisabled();
    expect(
      screen.getByRole("button", { name: "Move line 3 down" }),
    ).toBeDisabled();
  });

  it("supports keyboard reordering (ArrowUp, ArrowDown, Home, End) on the drag handle", () => {
    const onMove = vi.fn();
    const onMoveToIndex = vi.fn();
    render(
      <LineReorderControls
        lineId="line-2"
        index={1}
        total={4}
        onMove={onMove}
        onMoveToIndex={onMoveToIndex}
      />,
    );

    const handle = screen.getByRole("button", {
      name: "Drag to reorder line 2",
    });
    fireEvent.keyDown(handle, { key: "ArrowUp" });
    fireEvent.keyDown(handle, { key: "ArrowDown" });
    fireEvent.keyDown(handle, { key: "Home" });
    fireEvent.keyDown(handle, { key: "End" });

    expect(onMove).toHaveBeenNthCalledWith(1, "line-2", "up");
    expect(onMove).toHaveBeenNthCalledWith(2, "line-2", "down");
    expect(onMoveToIndex).toHaveBeenNthCalledWith(1, "line-2", 0);
    expect(onMoveToIndex).toHaveBeenNthCalledWith(2, "line-2", 3);
  });

  it("supports HTML5 drag-and-drop reordering", () => {
    const onMove = vi.fn();
    const onMoveToIndex = vi.fn();
    const onDragStartLine = vi.fn();
    const onDropOnLine = vi.fn();
    render(
      <LineReorderControls
        lineId="line-2"
        index={1}
        total={3}
        onMove={onMove}
        onMoveToIndex={onMoveToIndex}
        onDragStartLine={onDragStartLine}
        onDropOnLine={onDropOnLine}
      />,
    );

    const handle = screen.getByRole("button", {
      name: "Drag to reorder line 2",
    });
    const group = screen.getByRole("group", { name: "Reorder line 2" });
    const dataTransfer = {
      setData: vi.fn(),
      getData: vi.fn(() => "line-1"),
      effectAllowed: "",
      dropEffect: "",
    };

    fireEvent.dragStart(handle, { dataTransfer });
    expect(dataTransfer.setData).toHaveBeenCalledWith("text/plain", "line-2");
    expect(onDragStartLine).toHaveBeenCalledWith("line-2", 1);

    fireEvent.dragOver(group, { dataTransfer });
    fireEvent.drop(group, { dataTransfer });
    expect(onDropOnLine).toHaveBeenCalledWith("line-1", 1);
  });

  it("detects Alt+ArrowUp and Alt+ArrowDown via lineReorderDirectionFromKey", () => {
    expect(
      lineReorderDirectionFromKey({
        key: "ArrowUp",
        altKey: true,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
      }),
    ).toBe("up");
    expect(
      lineReorderDirectionFromKey({
        key: "ArrowDown",
        altKey: true,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
      }),
    ).toBe("down");
    expect(
      lineReorderDirectionFromKey({
        key: "ArrowUp",
        altKey: false,
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
      }),
    ).toBeNull();
  });
});
