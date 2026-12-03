import type { PointerEvent } from "react";

/**
 * The class the pan library excludes. It marks the element under a press the
 * canvas has taken (a move of the selection or of picked points), and only
 * until that press ends, so Space+drag and middle-drag still pan from
 * anywhere, a selected box or picked point included.
 */
export const PRESS_TAKEN_CLASS = "pe-press-taken";

/**
 * Keeps the pan library off a press the canvas takes. The library decides on
 * mousedown (touchstart for touch): a cancelled pointerdown sends no
 * mousedown, and the class covers the touch path, which preventDefault on a
 * pointerdown does not stop.
 */
export function takePress(event: PointerEvent<Element>) {
  event.preventDefault();
  const target = event.target;
  if (!(target instanceof Element)) return;
  target.classList.add(PRESS_TAKEN_CLASS);
  const release = () => {
    target.classList.remove(PRESS_TAKEN_CLASS);
    window.removeEventListener("pointerup", release, true);
    window.removeEventListener("pointercancel", release, true);
  };
  window.addEventListener("pointerup", release, true);
  window.addEventListener("pointercancel", release, true);
}
