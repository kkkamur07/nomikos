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
  /** The model layer the shown reading comes from; null for Ground truth. */
  layerId: string | null;
};

export type JoinSides = { previous: JoinSide; current: JoinSide };

/**
 * The lines whose shown model reading must be saved as Ground truth before
 * the join, in reading order. The server joins Ground truth with Ground
 * truth and each model layer with the same layer, so the joined row shows
 * only one half when the two lines show different kinds of text:
 *
 * - one Ground truth line and one model-only line: save the model reading;
 * - two model-only lines showing readings from different layers: save both.
 *
 * Saved first, both halves land in the joined Ground truth. Two Ground truth
 * lines, or two model-only lines on one layer, join as they are. A line
 * showing no text has nothing to lose and is never saved.
 */
export function joinSidesToSaveFirst(sides: JoinSides): (keyof JoinSides)[] {
  const { previous, current } = sides;
  let toSave: (keyof JoinSides)[];
  if (previous.groundTruth !== current.groundTruth) {
    toSave = [previous.groundTruth ? "current" : "previous"];
  } else if (!previous.groundTruth && previous.layerId !== current.layerId) {
    toSave = ["previous", "current"];
  } else {
    toSave = [];
  }
  return toSave.filter((key) => sides[key].text.trim() !== "");
}
