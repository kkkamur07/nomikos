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
 * box also notes whether its last input was a history undo, until the next
 * typed input or a new baseline.
 *
 * Only boxes that register here are affected: the tag picker, settings and
 * every other input keep all their keys.
 */
type LineTextState = { baseline: string; redoAvailable: boolean };

const states = new WeakMap<HTMLElement, LineTextState>();

function noteInput(event: Event): void {
  const state = states.get(event.currentTarget as HTMLElement);
  if (!state) return;
  const { inputType } = event as InputEvent;
  if (inputType === "historyUndo") state.redoAvailable = true;
  // A redo may leave more to redo; only new typing ends the redo history.
  else if (inputType !== "historyRedo") state.redoAvailable = false;
}

/** The text ``element`` holds now counts as nothing typed, nothing to redo. */
export function markLineTextBaseline(
  element: HTMLTextAreaElement | null,
  value: string = element?.value ?? "",
): void {
  if (!element) return;
  if (!states.has(element)) element.addEventListener("input", noteInput);
  states.set(element, { baseline: value, redoAvailable: false });
}

/** True for a registered line text box that holds its baseline text. */
export function lineTextHasNoTypingToUndo(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLTextAreaElement)) return false;
  const state = states.get(target);
  return state !== undefined && state.baseline === target.value;
}

/**
 * True for a registered line text box with no text redo of its own: no text
 * undo has happened since the last new typing or baseline. Typed changes do
 * not matter here; the browser has nothing to redo for them either.
 */
export function lineTextHasNothingToRedo(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLTextAreaElement)) return false;
  const state = states.get(target);
  return state !== undefined && !state.redoAvailable;
}
