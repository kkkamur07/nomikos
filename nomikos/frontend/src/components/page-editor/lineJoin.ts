/**
 * Where the caret lands in a joined line: before the text the later line
 * held, which the server appended after a space. When that text is not at
 * the end (the later line held nothing, or its model reading is hidden behind
 * the joined Ground truth) the caret goes to the end.
 */
export function joinCaret(joined: string, tail: string): number {
  return tail !== "" && joined.endsWith(tail)
    ? joined.length - tail.length
    : joined.length;
}
