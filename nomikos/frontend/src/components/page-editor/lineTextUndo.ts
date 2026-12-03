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
 * Only boxes that register here are affected: the tag picker, settings and
 * every other input keep all their keys.
 */
const baselines = new WeakMap<HTMLElement, string>();

/** The text ``element`` holds now counts as nothing typed. */
export function markLineTextBaseline(
  element: HTMLTextAreaElement | null,
  value: string = element?.value ?? "",
): void {
  if (element) baselines.set(element, value);
}

/** True for a registered line text box that holds its baseline text. */
export function lineTextHasNoTypingToUndo(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLTextAreaElement)) return false;
  const baseline = baselines.get(target);
  return baseline !== undefined && baseline === target.value;
}
