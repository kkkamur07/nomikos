import { fireEvent, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { markLineTextBaseline } from "../components/page-editor/lineTextUndo";
import { useKeyboardShortcuts } from "./useKeyboardShortcuts";

function focused<K extends keyof HTMLElementTagNameMap>(tag: K) {
  const element = document.body.appendChild(document.createElement(tag));
  element.focus();
  return element;
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("useKeyboardShortcuts", () => {
  it("runs the handler bound to a key pressed on the page", () => {
    const onDrawBox = vi.fn();
    const onUndo = vi.fn();
    const onRedo = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onDrawBox, onUndo, onRedo }));

    fireEvent.keyDown(window, { key: "B" });
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    fireEvent.keyDown(window, { key: "z", metaKey: true, shiftKey: true });
    fireEvent.keyDown(window, { key: "y", ctrlKey: true });

    expect(onDrawBox).toHaveBeenCalledTimes(1);
    expect(onUndo).toHaveBeenCalledTimes(1);
    expect(onRedo).toHaveBeenCalledTimes(2);
  });

  it("supports cross-platform Undo and Redo chords on Windows, Linux, and macOS", () => {
    const onUndo = vi.fn();
    const onRedo = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));

    // Windows / Linux
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    fireEvent.keyDown(window, { key: "Z", ctrlKey: true, shiftKey: true });
    fireEvent.keyDown(window, { key: "y", ctrlKey: true });
    // macOS
    fireEvent.keyDown(window, { key: "z", metaKey: true });
    fireEvent.keyDown(window, { key: "Z", metaKey: true, shiftKey: true });

    expect(onUndo).toHaveBeenCalledTimes(2);
    expect(onRedo).toHaveBeenCalledTimes(3);
  });

  it("handles Undo and Redo on non-Latin keyboard layouts via event.code", () => {
    const onUndo = vi.fn();
    const onRedo = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));

    // Greek layout: physical KeyZ produces "ζ", physical KeyY produces "υ"
    fireEvent.keyDown(window, { key: "ζ", code: "KeyZ", ctrlKey: true });
    fireEvent.keyDown(window, { key: "ζ", code: "KeyZ", metaKey: true });
    fireEvent.keyDown(window, {
      key: "Ζ",
      code: "KeyZ",
      ctrlKey: true,
      shiftKey: true,
    });
    fireEvent.keyDown(window, { key: "υ", code: "KeyY", ctrlKey: true });

    expect(onUndo).toHaveBeenCalledTimes(2);
    expect(onRedo).toHaveBeenCalledTimes(2);
  });

  it("ignores AltGr (ctrlKey + altKey), IME composition, and Ctrl+Shift+Y", () => {
    const onUndo = vi.fn();
    const onRedo = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));

    fireEvent.keyDown(window, { key: "z", ctrlKey: true, altKey: true });
    fireEvent.keyDown(window, { key: "y", ctrlKey: true, altKey: true });
    fireEvent.keyDown(window, { key: "z", metaKey: true, altKey: true });
    fireEvent.keyDown(window, { key: "y", ctrlKey: true, shiftKey: true });
    window.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "z",
        ctrlKey: true,
        isComposing: true,
        cancelable: true,
      }),
    );

    expect(onUndo).not.toHaveBeenCalled();
    expect(onRedo).not.toHaveBeenCalled();
  });

  it("does not treat Ctrl+B as the box tool", () => {
    const onDrawBox = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onDrawBox }));

    const notPrevented = fireEvent.keyDown(window, { key: "b", ctrlKey: true });

    expect(onDrawBox).not.toHaveBeenCalled();
    expect(notPrevented).toBe(true);
  });

  it.each(["input", "textarea", "select"] as const)(
    "leaves Delete, Backspace and letters to a focused <%s>",
    (tag) => {
      const onDelete = vi.fn();
      const onDrawPolygon = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onDelete, onDrawPolygon }));
      const control = focused(tag);

      const results = ["Backspace", "Delete", "p"].map((key) =>
        fireEvent.keyDown(control, { key }),
      );

      expect(onDelete).not.toHaveBeenCalled();
      expect(onDrawPolygon).not.toHaveBeenCalled();
      expect(results).toEqual([true, true, true]);
    },
  );

  it("leaves keys to a contenteditable region and to a listbox", () => {
    const onDelete = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onDelete }));
    const editable = focused("div");
    editable.setAttribute("contenteditable", "true");
    const listbox = focused("ul");
    listbox.setAttribute("role", "listbox");

    fireEvent.keyDown(editable, { key: "Delete" });
    fireEvent.keyDown(listbox, { key: "Backspace" });

    expect(onDelete).not.toHaveBeenCalled();
  });

  it("deletes when focus is on a button, which does not take text", () => {
    const onDelete = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onDelete }));

    fireEvent.keyDown(focused("button"), { key: "Delete" });

    expect(onDelete).toHaveBeenCalledTimes(1);
  });

  it("keeps the browser default for keys with no handler", () => {
    renderHook(() => useKeyboardShortcuts({ onDelete: undefined }));

    const keys = ["ArrowDown", "ArrowUp", "Backspace", "v", "PageDown"];
    const results = keys.map((key) => fireEvent.keyDown(window, { key }));

    expect(results).toEqual(keys.map(() => true));
  });

  it("prevents the default only for keys it handles, never for Enter", () => {
    const onNextPage = vi.fn();
    const onEnter = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onNextPage, onEnter }));

    const pageDown = fireEvent.keyDown(window, { key: "PageDown" });
    const enter = fireEvent.keyDown(window, { key: "Enter" });

    expect([pageDown, enter]).toEqual([false, true]);
    expect(onNextPage).toHaveBeenCalledTimes(1);
    expect(onEnter).toHaveBeenCalledTimes(1);
  });

  it("calls the handler from the latest render", () => {
    const first = vi.fn();
    const second = vi.fn();
    const view = renderHook(
      ({ onEscape }) => useKeyboardShortcuts({ onEscape }),
      { initialProps: { onEscape: first } },
    );
    view.rerender({ onEscape: second });

    fireEvent.keyDown(window, { key: "Escape" });

    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledTimes(1);
  });

  describe("in a line text box", () => {
    function lineBox(value: string) {
      const box = focused("textarea");
      box.value = value;
      markLineTextBaseline(box);
      return box;
    }

    it("hands Cmd+Z to the page when nothing was typed since focus", () => {
      const onUndo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onUndo }));
      const box = lineBox("abc");

      const notPrevented = fireEvent.keyDown(box, { key: "z", metaKey: true });

      expect(onUndo).toHaveBeenCalledTimes(1);
      expect(notPrevented).toBe(false);
    });

    it("leaves Cmd+Z to the browser while there is typing to undo", () => {
      const onUndo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onUndo }));
      const box = lineBox("abc");
      box.value = "abcd";

      const notPrevented = fireEvent.keyDown(box, { key: "z", metaKey: true });

      expect(onUndo).not.toHaveBeenCalled();
      expect(notPrevented).toBe(true);
    });

    // Rewritten (round 2): Redo used to follow Undo's rule (only at the
    // baseline); it now reaches the page whenever the box has no text redo,
    // typed changes or not, since the browser has nothing to redo for them.
    it("hands Redo (Cmd+Shift+Z, Ctrl+Y) to the page while the box has no text redo", () => {
      const onRedo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onRedo }));
      const box = lineBox("abc");

      fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true });
      fireEvent.keyDown(box, { key: "y", ctrlKey: true });
      box.value = "ab";
      fireEvent.input(box, { inputType: "deleteContentBackward" });
      const typed = [
        fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true }),
        fireEvent.keyDown(box, { key: "y", ctrlKey: true }),
      ];

      expect(onRedo).toHaveBeenCalledTimes(4);
      expect(typed).toEqual([false, false]);
    });

    it("counts a newly saved text as nothing typed", () => {
      const onUndo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onUndo }));
      const box = lineBox("abc");
      box.value = "abcd";
      markLineTextBaseline(box);

      fireEvent.keyDown(box, { key: "z", ctrlKey: true });

      expect(onUndo).toHaveBeenCalledTimes(1);
    });

    /** What the browser sends after its own text undo or redo. */
    function historyInput(
      box: HTMLTextAreaElement,
      value: string,
      inputType: string,
    ) {
      box.value = value;
      fireEvent.input(box, { inputType });
    }

    it("leaves Redo to the text after a text undo", () => {
      const onRedo = vi.fn();
      const onUndo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));
      const box = lineBox("abc");
      box.value = "abcd";
      fireEvent.input(box, { inputType: "insertText" });

      // Cmd+Z goes to the text, which takes the box back to its baseline.
      expect(fireEvent.keyDown(box, { key: "z", metaKey: true })).toBe(true);
      historyInput(box, "abc", "historyUndo");
      const results = [
        fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true }),
        fireEvent.keyDown(box, { key: "y", ctrlKey: true }),
      ];

      expect(results).toEqual([true, true]);
      expect(onRedo).not.toHaveBeenCalled();
      expect(onUndo).not.toHaveBeenCalled();

      // The text redo itself keeps the text's redo history.
      historyInput(box, "abcd", "historyRedo");
      historyInput(box, "abc", "historyUndo");
      fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true });
      expect(onRedo).not.toHaveBeenCalled();
    });

    it("hands Redo back to the page once every text undo is redone", () => {
      const onRedo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onRedo }));
      const box = lineBox("abc");
      historyInput(box, "abcd", "insertText");
      historyInput(box, "abcde", "insertText");
      historyInput(box, "abcd", "historyUndo");
      historyInput(box, "abc", "historyUndo");
      historyInput(box, "abcd", "historyRedo");

      // One text redo is still left, so the press stays with the box.
      expect(
        fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true }),
      ).toBe(true);
      expect(onRedo).not.toHaveBeenCalled();

      historyInput(box, "abcde", "historyRedo");
      expect(
        fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true }),
      ).toBe(false);
      expect(onRedo).toHaveBeenCalledTimes(1);
    });

    it("hands Redo back to the page after new typing or a new baseline", () => {
      const onRedo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onRedo }));
      const box = lineBox("abc");
      historyInput(box, "abc", "historyUndo");

      // New typing ends the text's redo, so the press goes to the page.
      box.value = "abcx";
      fireEvent.input(box, { inputType: "insertText" });
      fireEvent.keyDown(box, { key: "z", metaKey: true, shiftKey: true });
      expect(onRedo).toHaveBeenCalledTimes(1);

      // A save or refocus resets the baseline and the text's redo history.
      historyInput(box, "abc", "historyUndo");
      fireEvent.keyDown(box, { key: "y", ctrlKey: true });
      expect(onRedo).toHaveBeenCalledTimes(1);
      markLineTextBaseline(box);
      fireEvent.keyDown(box, { key: "y", ctrlKey: true });
      expect(onRedo).toHaveBeenCalledTimes(2);
    });

    it("keeps every other shortcut suppressed", () => {
      const onMerge = vi.fn();
      const onDelete = vi.fn();
      const onEscape = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onMerge, onDelete, onEscape }));
      const box = lineBox("abc");

      const results = ["m", "Delete", "Backspace", "Escape"].map((key) =>
        fireEvent.keyDown(box, { key }),
      );

      expect(onMerge).not.toHaveBeenCalled();
      expect(onDelete).not.toHaveBeenCalled();
      expect(onEscape).not.toHaveBeenCalled();
      expect(results).toEqual([true, true, true, true]);
    });
  });

  it("passes Cmd/Ctrl+Z and Redo through a focused <select> to the page", () => {
    const onUndo = vi.fn();
    const onRedo = vi.fn();
    renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));
    const select = focused("select");

    expect(fireEvent.keyDown(select, { key: "z", metaKey: true })).toBe(false);
    expect(fireEvent.keyDown(select, { key: "z", ctrlKey: true })).toBe(false);
    expect(
      fireEvent.keyDown(select, { key: "z", metaKey: true, shiftKey: true }),
    ).toBe(false);
    expect(fireEvent.keyDown(select, { key: "y", ctrlKey: true })).toBe(false);

    expect(onUndo).toHaveBeenCalledTimes(2);
    expect(onRedo).toHaveBeenCalledTimes(2);
  });

  it.each(["input", "textarea"] as const)(
    "never hands Cmd+Z from an unregistered <%s> to the page",
    (tag) => {
      const onUndo = vi.fn();
      const onRedo = vi.fn();
      renderHook(() => useKeyboardShortcuts({ onUndo, onRedo }));
      const control = focused(tag);

      const results = [
        fireEvent.keyDown(control, { key: "z", metaKey: true }),
        fireEvent.keyDown(control, { key: "y", ctrlKey: true }),
      ];

      expect(onUndo).not.toHaveBeenCalled();
      expect(onRedo).not.toHaveBeenCalled();
      expect(results).toEqual([true, true]);
    },
  );
});
