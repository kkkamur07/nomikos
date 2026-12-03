import {
  useCallback,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FocusEvent,
  type KeyboardEvent,
  type Ref,
} from "react";

import { ApiError } from "../../api/errors";
import type { ProjectTag } from "./hooks/useTags";
import {
  canonicalTagKey,
  exactTagMatch,
  filterTags,
  type TagKind,
} from "./tags";

type PickerOption =
  | { type: "tag"; tag: ProjectTag }
  | { type: "create"; name: string }
  | { type: "clear" };

/** A tag row that is not a plain option: renamed, confirming, or failed. */
type RowState =
  | { mode: "rename"; id: string; draft: string; error: string | null }
  | { mode: "confirm"; id: string; count: number; error: string | null }
  | { mode: "error"; id: string; message: string };

export type PageEditorTagPickerProps = {
  kind: TagKind;
  tags: ProjectTag[];
  /** The tag set now, or null. */
  value: string | null;
  onSelect: (tagId: string | null) => void;
  /** Creates (or finds) the tag a typed name canonicalizes to. */
  onCreate: (kind: TagKind, name: string) => Promise<ProjectTag | null>;
  ariaLabel: string;
  placeholder?: string;
  autoFocus?: boolean;
  /** Open the list as soon as the picker mounts (a popover picker). */
  defaultOpen?: boolean;
  /** Called when the list closes without a choice (Escape or leaving). */
  onDismiss?: () => void;
  inputRef?: Ref<HTMLInputElement>;
  /** Open the list above the input, for a picker near the bottom edge. */
  openUpward?: boolean;
  style?: CSSProperties;
  /** Renames a tag; a thrown error's message shows in the row. */
  onRename?: (tagId: string, name: string) => Promise<unknown>;
  /** Deletes a tag; a 409 `TAG_IN_USE` asks before `cascade`. */
  onDelete?: (tagId: string, options?: { cascade?: boolean }) => Promise<void>;
};

/** The neutral dot of a tag that has no colour. */
const NO_COLOUR = "#a8a29e";

export function tagColour(tag: { color: string | null } | undefined): string {
  return tag?.color || NO_COLOUR;
}

function pickerOptions(
  tags: ProjectTag[],
  query: string,
  value: string | null,
): PickerOption[] {
  const exact = exactTagMatch(tags, query);
  const matches = filterTags(tags, query);
  const ordered = exact
    ? [exact, ...matches.filter((tag) => tag.id !== exact.id)]
    : matches;
  const options: PickerOption[] = ordered.map((tag) => ({ type: "tag", tag }));
  if (!exact && query.trim() !== "" && canonicalTagKey(query) !== null) {
    options.push({ type: "create", name: query.trim() });
  }
  if (value !== null && query.trim() === "") options.push({ type: "clear" });
  return options;
}

/** How many uses a refused delete reported, or null for another refusal. */
function usageCount(error: unknown): number | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  const count = error.detail?.usage_count;
  return error.detail?.code === "TAG_IN_USE" && typeof count === "number"
    ? count
    : null;
}

function messageOf(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

/**
 * A compact tag combobox: type to filter, arrows and Enter to choose, Enter
 * on a new name creates it, Escape closes. Each option is a colour dot and
 * the tag's name.
 *
 * With `onRename` and `onDelete`, the hovered or active tag row also shows a
 * pencil and an x. From the filter input, F2 renames the active tag, and
 * Delete (caret at the end) or Cmd/Ctrl+Backspace (caret at the start)
 * deletes it: each only where the key would not change the filter text.
 * A rename is edited in the row (Enter saves, Escape cancels); a tag in use
 * asks once in the row before it is removed everywhere.
 */
export function PageEditorTagPicker({
  kind,
  tags,
  value,
  onSelect,
  onCreate,
  ariaLabel,
  placeholder = "Tag",
  autoFocus = false,
  defaultOpen = false,
  onDismiss,
  inputRef,
  openUpward = false,
  style,
  onRename,
  onDelete,
}: PageEditorTagPickerProps) {
  const listId = useId();
  const [open, setOpen] = useState(defaultOpen);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(-1);
  const [busy, setBusy] = useState(false);
  const [row, setRow] = useState<RowState | null>(null);
  const ownInputRef = useRef<HTMLInputElement | null>(null);
  const current = tags.find((tag) => tag.id === value);
  const options = useMemo(
    () => pickerOptions(tags, query, value),
    [tags, query, value],
  );
  const editable = Boolean(onRename && onDelete);

  const setInputRef = useCallback(
    (node: HTMLInputElement | null) => {
      ownInputRef.current = node;
      if (typeof inputRef === "function") inputRef(node);
      else if (inputRef) inputRef.current = node;
    },
    [inputRef],
  );

  function close() {
    setOpen(false);
    setQuery("");
    setActive(-1);
    setRow(null);
  }

  /** Back to the plain list, focus in the filter input. */
  function endRow() {
    setRow(null);
    ownInputRef.current?.focus();
  }

  function startRename(tag: ProjectTag) {
    setRow({ mode: "rename", id: tag.id, draft: tag.name, error: null });
  }

  async function saveRename() {
    if (row?.mode !== "rename" || !onRename || busy) return;
    const { id, draft } = row;
    const name = draft.trim();
    if (name === "" || name === tags.find((tag) => tag.id === id)?.name) {
      endRow();
      return;
    }
    setBusy(true);
    try {
      await onRename(id, name);
      endRow();
    } catch (error) {
      setRow((now) =>
        now?.mode === "rename" && now.id === id
          ? { ...now, error: messageOf(error, "Could not rename the tag.") }
          : now,
      );
    } finally {
      setBusy(false);
    }
  }

  async function removeTag(tag: ProjectTag, cascade: boolean) {
    if (!onDelete || busy) return;
    setBusy(true);
    try {
      await onDelete(tag.id, cascade ? { cascade: true } : undefined);
      setActive((index) => Math.max(0, Math.min(index, options.length - 2)));
      endRow();
    } catch (error) {
      const count = cascade ? null : usageCount(error);
      const message = messageOf(error, "Could not delete the tag.");
      setRow((now) =>
        count !== null
          ? { mode: "confirm", id: tag.id, count, error: null }
          : cascade && now?.mode === "confirm" && now.id === tag.id
            ? { ...now, error: message }
            : { mode: "error", id: tag.id, message },
      );
    } finally {
      setBusy(false);
    }
  }

  /** F2, or a delete key that would not change the filter text. */
  function rowShortcut(event: KeyboardEvent<HTMLInputElement>): boolean {
    const option = options[active];
    if (!open || !editable || option?.type !== "tag") return false;
    const input = event.currentTarget;
    const caret = input.selectionStart === input.selectionEnd;
    const atEnd = caret && input.selectionEnd === input.value.length;
    const atStart = caret && input.selectionStart === 0;
    if (event.key === "F2") {
      startRename(option.tag);
    } else if (
      (event.key === "Delete" && atEnd) ||
      (event.key === "Backspace" && (event.metaKey || event.ctrlKey) && atStart)
    ) {
      void removeTag(option.tag, false);
    } else {
      return false;
    }
    event.preventDefault();
    return true;
  }

  function onListKeyDown(event: KeyboardEvent<HTMLUListElement>) {
    // Keys in the row controls stay in the picker, as the input's do.
    event.stopPropagation();
    if (event.key !== "Escape") return;
    event.preventDefault();
    endRow();
  }

  function onPickerBlur(event: FocusEvent<HTMLSpanElement>) {
    // Focus moving to a row's controls keeps the list open.
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    if (busy) return;
    const wasOpen = open;
    close();
    if (wasOpen) onDismiss?.();
  }

  function openList() {
    setOpen(true);
    setActive(
      pickerOptions(tags, "", value).findIndex(
        (option) => option.type === "tag" && option.tag.id === value,
      ),
    );
  }

  async function choose(option: PickerOption | undefined) {
    if (!option) return;
    if (option.type === "clear") {
      onSelect(null);
    } else if (option.type === "tag") {
      onSelect(option.tag.id);
    } else {
      setBusy(true);
      const created = await onCreate(kind, option.name);
      setBusy(false);
      if (created) onSelect(created.id);
    }
    close();
  }

  function onKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape") {
      if (!open && !onDismiss) return;
      event.preventDefault();
      event.stopPropagation();
      close();
      onDismiss?.();
      return;
    }
    // Typing keys stay in the picker: the editor's shortcuts are not for it.
    event.stopPropagation();
    if (rowShortcut(event)) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!open) {
        openList();
        return;
      }
      setActive((index) => Math.min(index + 1, options.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive((index) => Math.max(index - 1, 0));
    } else if (event.key === "Enter") {
      event.preventDefault();
      if (!open) {
        openList();
        return;
      }
      void choose(options[active]);
    }
  }

  const activeId =
    open && active >= 0 && active < options.length
      ? `${listId}-${active}`
      : undefined;

  return (
    <span className="pe-tag-picker" style={style} onBlur={onPickerBlur}>
      <i
        className="pe-tag-dot pe-tag-picker__dot"
        aria-hidden="true"
        style={{
          background: current ? tagColour(current) : "transparent",
        }}
      />
      <input
        ref={setInputRef}
        type="text"
        role="combobox"
        className="pe-tag-picker__input"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={activeId}
        aria-busy={busy || undefined}
        placeholder={placeholder}
        autoFocus={autoFocus}
        spellCheck={false}
        value={open ? query : (current?.name ?? "")}
        onFocus={() => {
          if (!open) openList();
        }}
        onClick={() => {
          if (!open) openList();
        }}
        onChange={(event) => {
          setOpen(true);
          setQuery(event.target.value);
          setActive(0);
          setRow(null);
        }}
        onKeyDown={onKeyDown}
      />
      {open && options.length > 0 ? (
        <ul
          id={listId}
          role="listbox"
          className={
            openUpward
              ? "pe-tag-picker__list pe-tag-picker__list--up"
              : "pe-tag-picker__list"
          }
          onKeyDown={onListKeyDown}
        >
          {options.map((option, index) => {
            const id = `${listId}-${index}`;
            const isActive = index === active;
            const className = isActive
              ? "pe-tag-picker__option is-active"
              : "pe-tag-picker__option";
            const tag = option.type === "tag" ? option.tag : null;
            const state = tag && row?.id === tag.id ? row : null;
            if (tag && state?.mode === "rename") {
              return (
                <li
                  key={tag.id}
                  id={id}
                  role="option"
                  aria-selected={isActive}
                  className={`${className} is-editing`}
                >
                  <i
                    className="pe-tag-dot"
                    aria-hidden="true"
                    style={{ background: tagColour(tag) }}
                  />
                  <input
                    type="text"
                    className="pe-tag-picker__rename"
                    aria-label={`New name for ${tag.name}`}
                    aria-invalid={state.error ? true : undefined}
                    autoFocus
                    spellCheck={false}
                    value={state.draft}
                    onFocus={(event) => event.currentTarget.select()}
                    onChange={(event) =>
                      setRow({
                        ...state,
                        draft: event.target.value,
                        error: null,
                      })
                    }
                    onKeyDown={(event) => {
                      if (event.key !== "Enter") return;
                      event.preventDefault();
                      void saveRename();
                    }}
                  />
                  {state.error ? (
                    <span className="pe-tag-picker__error" role="alert">
                      {state.error}
                    </span>
                  ) : null}
                </li>
              );
            }
            if (tag && state?.mode === "confirm") {
              return (
                <li
                  key={tag.id}
                  id={id}
                  role="option"
                  aria-selected={isActive}
                  className={`${className} is-editing`}
                  onMouseDown={(event) => event.preventDefault()}
                >
                  <span className="pe-tag-picker__confirm">
                    {state.count > 0
                      ? `Used on ${state.count} ${state.count === 1 ? "item" : "items"}.`
                      : "In use."}{" "}
                    Remove everywhere?
                  </span>
                  <button
                    type="button"
                    className="pe-tag-picker__remove"
                    autoFocus
                    onClick={() => void removeTag(tag, true)}
                  >
                    Remove
                  </button>
                  <button type="button" onClick={endRow}>
                    Cancel
                  </button>
                  {state.error ? (
                    <span className="pe-tag-picker__error" role="alert">
                      {state.error}
                    </span>
                  ) : null}
                </li>
              );
            }
            return (
              <li
                key={tag ? tag.id : `__${option.type}`}
                id={id}
                role="option"
                aria-selected={isActive}
                className={className}
                // Keeps focus in the input, so blur does not close the list
                // before the click lands.
                onMouseDown={(event) => event.preventDefault()}
                onMouseEnter={() => setActive(index)}
                onClick={() => void choose(option)}
              >
                {tag ? (
                  <>
                    <i
                      className="pe-tag-dot"
                      aria-hidden="true"
                      style={{ background: tagColour(tag) }}
                    />
                    <span className="pe-tag-picker__name">{tag.name}</span>
                    {editable ? (
                      <span className="pe-tag-picker__actions">
                        <button
                          type="button"
                          aria-label={`Rename ${tag.name}`}
                          title="Rename (F2)"
                          onClick={(event) => {
                            event.stopPropagation();
                            startRename(tag);
                          }}
                        >
                          ✎
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete ${tag.name}`}
                          title="Delete"
                          onClick={(event) => {
                            event.stopPropagation();
                            void removeTag(tag, false);
                          }}
                        >
                          ×
                        </button>
                      </span>
                    ) : null}
                    {state?.mode === "error" ? (
                      <span className="pe-tag-picker__error" role="alert">
                        {state.message}
                      </span>
                    ) : null}
                  </>
                ) : option.type === "create" ? (
                  <span className="pe-tag-picker__create">
                    Create “{option.name}”
                  </span>
                ) : (
                  <span className="pe-tag-picker__clear">No tag</span>
                )}
              </li>
            );
          })}
        </ul>
      ) : null}
    </span>
  );
}
