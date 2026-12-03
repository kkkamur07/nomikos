export type TagKind = "structure" | "text";

const RESERVED_KEYS: ReadonlySet<string> = new Set([
  "nomikos",
  "structure",
  "readingorder",
  "split",
]);
const MAX_KEY_LENGTH = 64;
const FORBIDDEN_KEY_CHARS = /[{};:]/;

/**
 * The canonical key of a tag name, or null when the name is unusable.
 *
 * Rule: NFC normalize, trim, lowercase, every run of whitespace, underscores
 * and hyphens becomes one hyphen, strip leading and trailing hyphens. The key
 * must be 1..64 code points, contain none of `{ } ; :` and not be reserved.
 *
 * This is a client-side preview only. Python's `casefold` also maps ß to ss
 * (and a few other characters that `toLowerCase` leaves alone), so the server
 * is authoritative and may produce a different key for such names.
 */
export function canonicalTagKey(name: string): string | null {
  const key = name
    .normalize("NFC")
    .trim()
    .toLowerCase()
    .replace(/[\s_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (key === "") return null;
  if (Array.from(key).length > MAX_KEY_LENGTH) return null;
  if (FORBIDDEN_KEY_CHARS.test(key)) return null;
  if (RESERVED_KEYS.has(key)) return null;
  return key;
}

/**
 * Tags matching `query` (case-insensitive, on name or key): prefix matches
 * first, then substring matches, each group in input order. An empty query
 * returns every tag in input order.
 */
export function filterTags<T extends { key: string; name: string }>(
  tags: T[],
  query: string,
): T[] {
  const q = query.normalize("NFC").trim().toLowerCase();
  if (q === "") return [...tags];
  const prefix: T[] = [];
  const inside: T[] = [];
  for (const tag of tags) {
    const name = tag.name.toLowerCase();
    const key = tag.key.toLowerCase();
    if (name.startsWith(q) || key.startsWith(q)) prefix.push(tag);
    else if (name.includes(q) || key.includes(q)) inside.push(tag);
  }
  return [...prefix, ...inside];
}

/**
 * The existing tag whose key equals the canonical key of `query`, so Enter
 * picks it instead of creating a duplicate.
 */
export function exactTagMatch<T extends { key: string }>(
  tags: T[],
  query: string,
): T | undefined {
  const key = canonicalTagKey(query);
  if (key === null) return undefined;
  return tags.find((tag) => tag.key === key);
}
