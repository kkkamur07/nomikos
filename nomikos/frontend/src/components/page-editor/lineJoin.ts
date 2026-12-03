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

/** One line of a Backspace join as its text box shows it. */
export type JoinSide = {
  /** The line holds Ground truth (after any draft was saved). */
  groundTruth: boolean;
  /** The text the box shows: its Ground truth, or else its model reading. */
  text: string;
};

export type JoinSides = { previous: JoinSide; current: JoinSide };

/**
 * The line whose shown model reading must be saved as Ground truth before the
 * join, or null. The server joins Ground truth with Ground truth and a model
 * layer with its own layer, so a Ground truth line joined to a model-only one
 * would show only the Ground truth half; saving the model reading first puts
 * both halves in the joined Ground truth. Two Ground truth lines, or two
 * model-only ones, join as they are.
 */
export function joinSideToSaveFirst(sides: JoinSides): keyof JoinSides | null {
  const { previous, current } = sides;
  if (previous.groundTruth === current.groundTruth) return null;
  const modelOnly = previous.groundTruth ? "current" : "previous";
  return sides[modelOnly].text.trim() === "" ? null : modelOnly;
}
