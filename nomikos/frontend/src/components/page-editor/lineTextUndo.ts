/**
 * Cmd/Ctrl+Z inside a line's text box: typing first, then the page.
 *
 * A text box owns its keys, so the page shortcuts stay out of it. Undo is the
 * exception: after a merge the caret is often still in a line box, and the
 * browser's text undo there has nothing to give back, so the press would do
 * nothing. Each line text box records the text it held when it took focus or
 * was last saved; while it still holds exactly that, there is no typing to
 * undo and the press goes to the page instead.
 *
 * Redo has a second condition: after a text undo the box holds its baseline
 * again but has a text redo of its own, which the press must reach. So each
 * box also counts its text redo depth: one more for each history undo, one
 * less for each history redo, and back to nothing on new typing or a new
 * baseline. Redo stays with the box only while that count is above zero.
 *
 * Only boxes that register here are affected: the tag picker, settings and
 * every other input keep all their keys.
 */
type LineTextState = { baseline: string; redoDepth: number };

const states = new WeakMap<HTMLElement, LineTextState>();

function noteInput(event: Event): void {
  const state = states.get(event.currentTarget as HTMLElement);
  if (!state) return;
  const inputType = (event as InputEvent).inputType ?? "";
  if (inputType === "historyUndo") state.redoDepth += 1;
  else if (inputType === "historyRedo")
    state.redoDepth = Math.max(0, state.redoDepth - 1);
  // New typing ends the text's redo history.
  else state.redoDepth = 0;
}

type TextControl = HTMLTextAreaElement | HTMLInputElement;

function isTextControl(target: EventTarget | null): target is TextControl {
  return (
    target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement
  );
}

/** The text ``element`` holds now counts as nothing typed, nothing to redo. */
export function markLineTextBaseline(
  element: TextControl | null,
  value: string = element?.value ?? "",
): void {
  if (!element) return;
  if (!states.has(element)) element.addEventListener("input", noteInput);
  states.set(element, { baseline: value, redoDepth: 0 });
}

/** True for a registered line text box that holds its baseline text. */
export function lineTextHasNoTypingToUndo(target: EventTarget | null): boolean {
  if (!isTextControl(target)) return false;
  const state = states.get(target);
  return state !== undefined && state.baseline === target.value;
}

/**
 * True for a registered line text box with no text redo of its own: every
 * text undo since the last new typing or baseline has been redone. Typed
 * changes do not matter here; the browser has nothing to redo for them either.
 */
export function lineTextHasNothingToRedo(target: EventTarget | null): boolean {
  if (!isTextControl(target)) return false;
  const state = states.get(target);
  return state !== undefined && state.redoDepth === 0;
}
