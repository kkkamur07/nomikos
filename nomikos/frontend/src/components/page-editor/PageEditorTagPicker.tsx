import {
  useId,
  useMemo,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type Ref,
} from "react";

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

/**
 * A compact tag combobox: type to filter, arrows and Enter to choose, Enter
 * on a new name creates it, Escape closes. Each option is a colour dot and
 * the tag's name.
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
}: PageEditorTagPickerProps) {
  const listId = useId();
  const [open, setOpen] = useState(defaultOpen);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(-1);
  const [busy, setBusy] = useState(false);
  const current = tags.find((tag) => tag.id === value);
  const options = useMemo(
    () => pickerOptions(tags, query, value),
    [tags, query, value],
  );

  function close() {
    setOpen(false);
    setQuery("");
    setActive(-1);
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
    <span className="pe-tag-picker" style={style}>
      <i
        className="pe-tag-dot pe-tag-picker__dot"
        aria-hidden="true"
        style={{
          background: current ? tagColour(current) : "transparent",
        }}
      />
      <input
        ref={inputRef}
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
        }}
        onBlur={() => {
          if (busy) return;
          const wasOpen = open;
          close();
          if (wasOpen) onDismiss?.();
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
        >
          {options.map((option, index) => (
            <li
              key={option.type === "tag" ? option.tag.id : `__${option.type}`}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={index === active}
              className={
                index === active
                  ? "pe-tag-picker__option is-active"
                  : "pe-tag-picker__option"
              }
              // Keeps focus in the input, so blur does not close the list
              // before the click lands.
              onMouseDown={(event) => event.preventDefault()}
              onMouseEnter={() => setActive(index)}
              onClick={() => void choose(option)}
            >
              {option.type === "tag" ? (
                <>
                  <i
                    className="pe-tag-dot"
                    aria-hidden="true"
                    style={{ background: tagColour(option.tag) }}
                  />
                  {option.tag.name}
                </>
              ) : option.type === "create" ? (
                <span className="pe-tag-picker__create">
                  Create “{option.name}”
                </span>
              ) : (
                <span className="pe-tag-picker__clear">No tag</span>
              )}
            </li>
          ))}
        </ul>
      ) : null}
    </span>
  );
}
