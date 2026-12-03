import { useEffect, useId, useRef, useState } from "react";

import {
  EDITOR_SHORTCUTS,
  SHORTCUT_GROUPS,
  formatChord,
  isMacPlatform,
} from "./editorShortcutCatalog";

type PageEditorShortcutSheetProps = {
  open: boolean;
  onClose: () => void;
  isMac?: boolean;
};

export function PageEditorShortcutSheet({
  open,
  onClose,
  isMac = isMacPlatform(),
}: PageEditorShortcutSheetProps) {
  const titleId = useId();
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    const panel = panelRef.current;
    if (panel) (getFocusableElements(panel)[0] ?? panel).focus();

    // Captured on the window, ahead of every editor listener: while the sheet
    // is open no editor key reaches the page. Esc closes, Tab stays inside,
    // and "?" passes on to useShortcutSheet, which closes it.
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "?") return;
      event.stopImmediatePropagation();
      if (event.key === "Escape") {
        event.preventDefault();
        closeRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const current = panelRef.current;
      if (!current) return;
      const focusable = getFocusableElements(current);
      if (focusable.length === 0) {
        event.preventDefault();
        current.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [open]);

  if (!open) return null;

  return (
    <div
      className="pe-sheet-overlay"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={panelRef}
        className="pe-sheet"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <div className="pe-sheet__head">
          <h2 id={titleId} className="pe-sheet__heading">
            Keyboard shortcuts
          </h2>
          <span className="pe-sheet__hint">Esc to close</span>
          <button
            type="button"
            className="pe-sheet__close"
            aria-label="Close"
            onClick={onClose}
          >
            ×
          </button>
        </div>
        <div className="pe-sheet__grid">
          {SHORTCUT_GROUPS.map((group) => {
            const entries = EDITOR_SHORTCUTS.filter(
              (entry) => entry.group === group.id,
            );
            if (entries.length === 0) return null;
            return (
              <section key={group.id} className="pe-sheet__group">
                <h3 className="pe-sheet__title">{group.title}</h3>
                {group.note ? (
                  <p className="pe-sheet__note">{group.note}</p>
                ) : null}
                <ul className="pe-sheet__rows">
                  {entries.map((entry) => (
                    <li key={entry.id} className="pe-sheet__row">
                      <span className="pe-sheet__label">{entry.label}</span>
                      <span className="pe-sheet__keys">
                        {entry.keys.map((chord, index) => (
                          <span key={index} className="pe-sheet__alt">
                            {index > 0 ? (
                              <span className="pe-sheet__or"> or </span>
                            ) : null}
                            <kbd className="pe-sheet__kbd">
                              {formatChord(chord, isMac)}
                            </kbd>
                          </span>
                        ))}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function isTextField(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const editable = target.getAttribute("contenteditable");
  if (editable !== null && editable !== "false") return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

/** Open state for the sheet; ``?`` toggles it outside text fields. */
export function useShortcutSheet(): {
  open: boolean;
  setOpen: (open: boolean) => void;
} {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "?") return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (isTextField(event.target)) return;
      event.preventDefault();
      setOpen((current) => !current);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return { open, setOpen };
}

function getFocusableElements(container: HTMLElement): HTMLElement[] {
  return Array.from(
    container.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    ),
  ).filter(
    (element) =>
      !element.hasAttribute("hidden") &&
      element.getAttribute("aria-hidden") !== "true",
  );
}
