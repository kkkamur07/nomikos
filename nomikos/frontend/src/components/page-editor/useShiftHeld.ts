import { useEffect, useState } from "react";

/**
 * Whether Shift is down. The pan library starts on the window's mousedown,
 * before a canvas handler could stop it, so a Shift+drag box only works if
 * panning is already off when the button goes down.
 */
export function useShiftHeld(): boolean {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Shift") setHeld(event.type === "keydown");
    }
    function release() {
      setHeld(false);
    }
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    window.addEventListener("blur", release);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
      window.removeEventListener("blur", release);
    };
  }, []);
  return held;
}
