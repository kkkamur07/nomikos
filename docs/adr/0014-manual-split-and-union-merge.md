# 0014. Manual split, union merge and bulk delete in the editor

- Status: Accepted
- Date: 2026-12-02

## Context

The editor could merge the lines a person picked, but only by keeping one row's text: when more
than one selected line carried ground truth or a pairing the route answered 409 and the person had
to choose whose text to keep, discarding the rest. The merged outline was an envelope built from
top and bottom chains, which is right for two pieces of one text line and wrong for a selection
that overlaps or sits at different heights. There was no manual split (only the segment-health
column split, which cuts where its own detector says) and no way to delete many lines at once.

## Decision

**Merge is a union, and no text is discarded.** `POST .../lines/merge` takes `{line_ids}` only.
The outline is the shapely union of the pieces (invalid ones repaired). If the pieces do not touch,
the union is closed with a mitred buffer of `+d` then `-d`, where `d` starts just over half the
widest gap between a piece and its nearest neighbour and grows until the result is one polygon.
Holes are dropped, and only duplicate and exactly collinear points are removed. The survivor
(which keeps its id, so its pairing and its rows) is the first selected line in reading order that
is paired, else the first with ground truth, else the first. Ground truth on the survivor becomes
the non-blank ground truth of every selected line joined in reading order with one space. Every
model layer (ADR 0013) present on the selection is joined the same way onto the survivor's row for
that layer: per-character scores are concatenated with the inserted space scored as the lower of
its neighbours (null if any piece has none), and the line confidence is the length-weighted mean.
The survivor's accepted-from reference is kept. The 409, `keep_text_from` and the conflict schemas
are removed.

**Split.** `POST .../lines/split` takes `{line_id, cut}`, with `cut.kind` either:

- `text_offset`: a caret in the text. The base text is `cut.text`, else the line's ground truth,
  else its first model layer. The cut is vertical at `offset / len(text)` along the baseline's
  x span (the outline's when there is no baseline), measured from the right for right-to-left
  text (the first strong bidi character is R or AL: Syriac, Hebrew, Arabic). The first piece in reading order (left, or right for rtl) gets
  `text[:offset]`, the second `text[offset:]`, as ground truth when the base was given or was
  ground truth; text taken from a model layer is not promoted to ground truth.
- `line`: two points of a stroke drawn on the canvas, extended past the outline. It must divide
  the segment into exactly two pieces of real area. The first piece is the left (rtl: right) one
  when the stroke is steeper than 45 degrees, else the upper one. All text stays on it, because a
  drawn stroke says nothing about where in the text it falls.

The original row becomes the first piece; a new row, inserted right after it, is the second, with
the origin columns copied as the segment-health split does. Model layers always stay on the first
piece. Baselines are the original clipped to each piece where it runs through that piece, else
derived from the piece's outline.

**Bulk delete.** `POST .../lines/bulk-delete` takes 1 to 500 distinct ids, with the access check
of the single delete. Any id not on the part is a 404 and nothing is deleted.

All three lock the part after the access check, renumber the whole part region first, and answer
the part's full line list. None takes an annotation history snapshot itself. The editor saves one
just before each (and writes nothing if that fails), then shows one status line, "Deleted 37
segments. Undo", that restores it; Cmd/Ctrl+Z takes it while it shows. It goes with the next
recorded edit, a page turn, or after 10 s.

For that Undo to be complete, a snapshot now also records each line's model-layer rows (layer id,
text, confidence, character scores) and the page-text lines paired to it, and a restore writes
them back after the line replace (a second transaction under the same part lock; a model layer
deleted since is skipped). Snapshots saved before this restore ground truth only, as before.
The editor's undo points are created with `purpose=undo` (kept in the state JSON, no
key means manual) and pruned apart from manual snapshots: each purpose keeps its newest five per
part, so undo points never push a manual snapshot out. The history list shows manual ones unless
asked for `purpose=undo`.

## Consequences

A merge can no longer lose a person's text, so the editor needs no conflict dialog. Joined text is
a starting point the person corrects. A gap closed by buffering also closes concave notches
narrower than the gap elsewhere on the outline. A union of many detailed outlines over the 256
point geometry cap is simplified just enough to fit, because a larger ring could not be saved back
through the editor.
