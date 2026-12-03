# Why segmentation polygons carry near-duplicate points (study, 2026-12-03)

## Answer

1. The clutter comes from two places. Neither is blla: blla serves zero edges under 3 px on all 653 lines, by construction.
2. **The health panel's fragment merge** (`segment_health/geometry.py` `merge_polygon_group`) is the worst offender. It samples the top and bottom of both pieces at the x of every vertex of every piece, so each chain picks up every other chain's columns. The result is 52 to 66% near-collinear vertices, 4 to 7% of edges under 2 px, and up to 282 points (over the 256 cap).
3. **ppocr serving** is the second source. 264 of 572 served polygons (46%) have at least one edge under 2 px, and 10% of vertices are near-collinear. The short edges are real one-pixel steps of the traced mask, rounded to whole pixels. Growth adds most of the collinear points (they go from 1.9% to 10.4% when growth is on).
4. Douglas-Peucker at **0.5 px**, kept only if the ring stays valid, removes them without measurable quality loss. On merges it removes 50 to 65% of points; on ppocr it removes 7%. Worst Hausdorff is 0.56 px, minimum IoU 0.976, no invalid rings, no crop box moves, and no crop pixel flips more than 1 px from the edge.
5. 0.5 px does **not** remove ppocr's 1 to 2 px wiggles, because each one is a real step of a pixel. Removing them needs a 1 px budget: cv2 DP 1 px cuts 36% of ppocr points, but moves 13 crop boxes and loses baseline on 9 lines. That trade is the user's call.
6. Build it in both places, with one shared function. In serving it covers the CLI and the API. In the backend it runs on segment ingest and on every merge and split output. It does not run on manual editor saves.

## Stages that add, round, dedupe or simplify points

| Stage | Where | What it does to points |
|---|---|---|
| blla decode | `nomikos_inference/architectures/blla/blla_decoder/lines.py:139` | Traced baseline-region boundary, `simplify(0.01)` (keeps almost every pixel step) |
| blla polygon | `blla_decoder/polygon.py:203-204` | Upper and lower seams `simplify(5)`; the ring is the raw "ceiling" (hundreds of points) |
| blla serving cleanup | `nomikos_inference/preprocessing/segment_geometry.py:119-148` via `blla_runtime.py:100` | Drops points closer than max(3 px, 2% of line height), then `approxPolyDP` at max(2 px, 1.5% of height), then drops close points again. Result: no edge under 3 px |
| blla cap | `segment_geometry.py:67-102` via `blla_runtime.py:121` | Clamps to 256 points (raising epsilon, then every k-th vertex) |
| ppocr contour fit | `nomikos_inference/architectures/ppocr_det/postprocessing.py:234-252` | `approxPolyDP` at detector resolution, unclip, then scales to the page **and rounds to whole pixels** |
| ppocr outline fit | `ppocr_det/polygons.py:155-199` via `refinement.py:172`, `response.py:96` | `approxPolyDP` at 0.5 px (`DEFAULT_OUTLINE_TOLERANCE_PX`); if over 64 points, raises epsilon, then subsamples by index (`polygons.py:182`); exact-duplicate dedupe; page clip |
| ppocr growth | `ppocr_det/polygons.py:402-530` via `refinement.py:231`, `response.py:149` | Rasterises at 3x, `findContours` with `CHAIN_APPROX_SIMPLE`, `approxPolyDP` at 1.5 supersampled px, **rounds to whole pixels** (`:504`), exact dedupe, 64-point cap by index (`:507`) |
| Segment ingest | `nomikos/backend/document/application/segment_merge_service.py:339` | Stores `line_data.points` unchanged |
| Editor save | `nomikos/backend/document/application/layout_service.py:121-124` | Stores the payload unchanged (schema cap 256 points, `document/api/schemas.py:37`) |
| Editor vertex edit | `nomikos/frontend/src/components/page-editor/canvasGeometry.ts:146` via `hooks/useLayoutMutations.ts:279` | On commit, drops points within 3 px of the last kept one |
| Editor edge click | `canvasGeometry.ts:258` | Inserts one rounded point on the clicked edge (refused within 0.9 of the hit radius of an existing vertex) |
| Editor union merge, split | `nomikos/backend/annotation/application/line_shapes.py:86-97, 161-193` | Shapely union; morphological close with mitre joins when the pieces do not touch; rounds; removes exact duplicates and **exactly** collinear points only; simplifies only above 256 points |
| Health fragment merge | `nomikos/backend/annotation/application/segment_health/geometry.py:248-336` via `finders.py:224`, applied at `segment_health_service.py:263` | Envelope at every vertex column of both pieces; rounds to 0.1 px; exact dedupe; **no cap** |
| PAGE XML export | `nomikos/backend/annotation/application/page_xml_geometry.py:129-143, 193` | Rounds to whole pixels, exact dedupe (export only, never written back) |
| PAGE XML import | `document/application/transcription_service.py` | Text only; no geometry is imported |

## Measurements

Sources:
- blla and ppocr: run locally through `nomikos_inference` with served defaults, on 8 real pages (one per manuscript, from the HF release raw folder): Armenian BnF 172 and UCLA, Greek Grec 1360 and SMMJ, Coptic Napoli and Vatican, Syriac Alqosh 65 and Chapter 4.
- "Stored on prod": the platform's PAGE XML export of the same 8 pages. These files are local; prod was not called.
- Local DB: read-only SELECT from `kalamos_editor`.
- Merges: up to 15 pairs per page and per source (blla, ppocr, stored). "Neighbour lines" merges consecutive lines in reading order; it is a stress case, since the health finder only offers same-row fragments. "Split then rejoined" cuts a line at its middle with `split_at_x` and merges it back, which is the realistic fragment case.

| Source | Polygons | Points median / p90 / max | Edges < 1 / 2 / 3 px | Polygons with an edge < 2 px | Turn < 5 deg | Spikes (turn > 170 deg) | Invalid |
|---|---|---|---|---|---|---|---|
| serving: blla | 653 | 19 / 40 / 57 | 0.0% / 0.0% / 0.0% | 0 | 0.4% | 0 | 0 |
| serving: ppocr | 572 | 42 / 63 / 64 | 0.0% / 1.9% / 8.8% | 264 | 10.4% | 0 | 0 |
| stored on prod (PAGE XML export) | 524 | 23 / 50 / 83 | 0.2% / 0.3% / 0.3% | 29 | 1.7% | 1 | 0 |
| stored, local DB (kraken + manual) | 322 | 55 / 74 / 113 | 0.0% / 0.0% / 0.1% | n/a | 1.5% | 5 | 1 |
| merge: envelope, split then rejoined | 360 | 64 / 118 / 148 | 0.0% / 4.1% / 10.3% | 196 | 51.9% | 0 | 0 |
| merge: envelope, neighbour lines | 360 | 116 / 206 / **282** | 0.0% / 6.8% / 16.2% | 243 | 66.3% | 0 | 0 |
| merge: union, split then rejoined | 360 | 34 / 63 / 80 | 0.0% / 0.9% / 3.0% | 77 | 11.2% | 0 | 0 |
| merge: union, neighbour lines | 360 | 42 / 82 / 117 | 0.0% / 1.1% / 3.4% | 90 | 7.2% | 92 | 0 |

No zero-area slivers were found in any source. The 92 "spikes" in neighbour unions are not needles. They are 1 to 2 px wide slits, up to about 190 px deep, where two lines nearly touch and the morphological close leaves a crack (81 of 360 rings).

ppocr attribution (`scripts/ppocr_attribution.py`, same 8 pages):

| ppocr variant | Points median / p90 / max | Edges < 2 / 3 px | Polygons with an edge < 2 px | Turn < 5 deg |
|---|---|---|---|---|
| served default (growth 1.35, outline 0.5 px) | 42 / 63 / 64 | 1.9% / 8.8% | 264 | 10.4% |
| growth off | 40 / 60 / 64 | 2.9% / 11.9% | 185 | 1.9% |
| outline fit 1.0 px | 21 / 51 / 64 | 0.1% / 1.4% | 15 | 11.1% |

The short edges are already there before growth. They come from the integer-rounded contour fit and survive the 0.5 px outline fit. Growth then adds the near-collinear points by rounding its re-traced contour to whole pixels. Many polygons sit at the 64-point cap (p90 63), where the index subsample can keep clusters.

## Cleanup simulation

Columns:
- **Removed:** share of points removed.
- **Hausdorff max:** in px, outline against outline.
- **IoU min:** worst polygon.
- **Base lost:** lines whose baseline length inside the polygon (0.5 px tolerance) shrank by more than 1 px.
- **Invalid:** rings that became invalid.
- **Box moved:** the recognition crop box changed. Crops are cut by rounding to whole pixels and calling `cv2.fillPoly`, as `calamari/preprocessing/crop.py` does.
- **Flip > 1 px:** lines where a crop pixel flipped more than 1 px from the original edge.

The full grid (drop under 1, 2 and 3 px; shapely DP at 0.5, 1, 1.5 and 2 px; Visvalingam at 0.5, 1, 2 and 4 px squared; cv2 DP; two combinations), with p99 values and the clutter left over, is in `tables/cleanup.md`.

| Source | Cleanup | Removed | Hausdorff max | IoU min | Base lost | Invalid | Box moved | Flip > 1 px |
|---|---|---|---|---|---|---|---|---|
| ppocr | drop < 2 px | 1.8% | 1.41 | 0.968 | 0 | 1 | 31 | 17 |
| ppocr | **cv2 DP 0.5 px, kept if valid** | 6.9% | 0.55 | 0.981 | 0 | 0 | 0 | 0 |
| ppocr | cv2 DP 1 px, kept if valid | 36.3% | 1.43 | 0.919 | 9 | 0 | 13 | 6 |
| ppocr | shapely DP 1 px | 36.2% | 1.87 | 0.906 | 12 | 0 | 62 | 26 |
| ppocr | Visvalingam 2 px squared | 2.1% | 1.41 | 0.993 | 0 | 0 | 5 | 0 |
| envelope, split rejoined | drop < 2 px | 3.8% | 1.57 | 0.978 | 3 | 0 | 19 | 4 |
| envelope, split rejoined | **cv2 DP 0.5 px, kept if valid** | 49.7% | 0.55 | 0.976 | 1 | 0 | 0 | 0 |
| envelope, split rejoined | cv2 DP 1 px, kept if valid | 56.5% | 1.43 | 0.939 | 6 | 0 | 4 | 9 |
| envelope, split rejoined | Visvalingam 2 px squared | 42.7% | 1.00 | 0.992 | 0 | 0 | 0 | 0 |
| envelope, neighbour lines | **cv2 DP 0.5 px, kept if valid** | 65.2% | 0.56 | 0.994 | 0 | 0 | 0 | 0 |
| union, split rejoined | **cv2 DP 0.5 px, kept if valid** | 7.0% | 0.55 | 0.976 | 1 | 0 | 0 | 0 |
| union, neighbour lines | **cv2 DP 0.5 px, kept if valid** | 3.5% | 0.55 | 0.994 | 0 | 0 | 0 | 7 (slits filled) |
| stored on prod | **cv2 DP 0.5 px, kept if valid** | 1.4% | 0.50 | 0.990 | 0 | 0 | 0 | 0 |
| blla | any setting up to 1 px | 0.0% | 0.69 | 0.900 (one tiny ring) | 0 | 0 | 0 | 0 |

Notes:
- **Crop changes.** At 0.5 px no crop box moves and no crop pixel flips more than 1 px from the edge. The one exception is neighbour unions, where DP closes the mouth of a slit and fills pixels deep inside it; that is a merge defect, not a cleanup one. At 1 px, every source has lines whose crop changes by up to 1.4 to 2 px. Dropping points closer than 2 px moves 31 ppocr crop boxes. So any setting at or above 1 px can change a crop by more than 1 px, and 0.5 px does not.
- **cv2 versus shapely.** cv2 `approxPolyDP` with a validity fallback gives the same numbers as shapely's topology-preserving simplify at 0.5 px. That matters because the inference wheel has no shapely.
- **The one "baseline lost" at 0.5 px** is a split-and-rejoined line whose baseline runs along the polygon's bottom edge.
- **Visvalingam at 2 px squared** is as safe as DP 0.5 on merges, but removes fewer points (43 against 50%) and does almost nothing on ppocr. DP is the simpler choice.

## Figures

Red dots: the polygon as produced. Green dots: after DP 0.5 px. Each figure shows the worst polygon of its source, chosen by count of edges under 2 px.

![Envelope merge, Greek SMMJ line 9: 206 points become 60](figures/envelope_merge_before_after.png)

![ppocr serving, Grec 1360 line 10, 7x close-up: a 1 to 2 px wiggle that DP 0.5 keeps (41 points both)](figures/ppocr_serving_before_after.png)

![Union merge of two neighbour lines, Grec 1360 line 9: the slit between the lines and the 1 to 2 px pairs DP 0.5 leaves (85 points become 78)](figures/union_merge_before_after.png)

## Recommendation

- **Algorithm and default.** Douglas-Peucker at 0.5 px on the closed ring. Keep the result only if it has at least 4 points and is still a simple polygon; otherwise keep the input. Use cv2, so the inference wheel needs no new dependency.
- **Where.**
  - Both serving and backend, through one function. The backend already imports `nomikos_inference`.
  - Serving covers the offline CLI and any API client. The backend covers older inference servers and its own merge and split geometry, which is where most of the clutter is made.
  - Not on manual editor saves: a human-placed vertex stays where it was put, and the editor already drops points within 3 px when a vertex edit is committed.
- **What it will not catch.**
  1. ppocr's one-pixel wiggles: 264 of 572 polygons keep an edge under 2 px; 1.6% of edges stay under 2 px after cleanup. They need the 1 px budget (open question 1).
  2. The union merge's slits between nearly touching lines. They need a fix in `_close_gaps`, not a simplifier.
  3. Clutter already stored on prod. Prod is mostly clean (1.4% removable), but merged lines stored there were not sampled.
  4. Handles that crowd together on screen at low zoom. Thinning that is a display question, not a geometry one.

## Build plan (for a separate branch after review; not built here)

**1. One function, in `nomikos_inference/preprocessing/segment_geometry.py`**

```python
TIDY_TOLERANCE_PX = 0.5

def tidy_ring(points: list[list[float]], *, tolerance_px: float = TIDY_TOLERANCE_PX) -> list[list[float]]:
    """Drop vertices that change the outline by less than ``tolerance_px``.

    Removes exact repeats and the closing point, runs cv2.approxPolyDP (closed) at
    ``tolerance_px``, and returns the input unchanged when the result has fewer than
    4 points or is not a simple ring (pyclipper.SimplifyPolygon gives more than one
    piece or a different area). Idempotent. Never adds or moves a vertex.
    """
```

Plus `tidy_ring_capped(points, max_points)`: `tidy_ring`, then the existing `clamp_polygon_vertices`.

**2. Call sites**

| Where | Call | Why |
|---|---|---|
| `nomikos_inference/architectures/ppocr_det/response.py:189, 202, 368` (every `SegmentLine` ppocr emits) | `tidy_ring` on the served points | 7% fewer points, collinear points from growth go |
| `nomikos_inference/architectures/blla/blla_runtime.py:121` (after `clamp_polygon_vertices`) | `tidy_ring` | No effect today (0%); keeps both adapters under one rule |
| `nomikos/backend/document/application/segment_merge_service.py:339` (`_kraken_line`) | `tidy_ring` on `line_data.points` and `mask` | Covers results from inference servers that predate the change; idempotent with serving |
| `nomikos/backend/annotation/application/segment_health/geometry.py:336` (`merge_polygon_group` return) | `tidy_ring_capped(..., 256)` | The worst source (50 to 65% removed); also fixes the missing cap (282 seen) |
| `nomikos/backend/annotation/application/line_shapes.py:92` (`_ring_from`, after `simplify_ring`) | `tidy_ring` | Union merge, split at x, split by line |
| Not called | `layout_service._upsert_line`, `create_part_line`, PAGE XML export | Human geometry stays as drawn; export already rounds |

The default is 0.5 px everywhere, with no new request parameter. If the 1 px option is chosen later, it becomes a ppocr serving parameter, not a new default.

**3. Tests that prove quality is kept**
- **Unit tests** in `tests/inference/unit/test_segment_geometry_tidy.py` (new):
  - collinear and exactly repeated points are removed;
  - a 1 px staircase step is kept (this documents the limit);
  - a ring whose simplification would self-intersect comes back unchanged;
  - never fewer than 4 points;
  - `tidy_ring(tidy_ring(x)) == tidy_ring(x)`;
  - the output is a subset of the input vertices.
- **Real-polygon fixture test** (same file), with a small JSON fixture in `tests/inference/fixtures/` (about 120 rings: ppocr, envelope and union merges, with baselines and image sizes, taken from this study's pages). Bounds for every ring:
  - Hausdorff to the original at most 0.6 px (measured max 0.56);
  - IoU at least 0.97 (measured min 0.976);
  - shapely `is_valid`;
  - baseline length inside the polygon (0.5 px tolerance) shrinks by no more than 1 px;
  - integer crop box unchanged;
  - no crop mask pixel flips more than 1 px from the original edge;
  - points removed on the envelope rings at least 40%, so a regression to a no-op fails.
- **Extend existing tests:**
  - `tests/inference/unit/test_ppocr_det_polygons.py` and `test_ppocr_det_growth.py`: served rings are tidy, with no vertex whose removal moves the outline by 0.5 px or less;
  - `tests/inference/unit/test_blla.py`: served rings unchanged;
  - `tests/nomikos/unit/test_line_shapes.py`: union and split outputs are tidy and within the bounds above;
  - `tests/nomikos/unit/test_segment_health.py`: `merge_polygon_group` output is tidy, at most 256 points, and covers both pieces (IoU against the shapely union at least 0.97);
  - `tests/nomikos/unit/test_document_segment_merge_apply.py`: ingest tidies points and mask.
- **Recognition gate** (not measured here): run the existing recognition benchmark on one Greek and one Syriac page before and after. The expectation is identical crops on every line, since no crop box moved at 0.5 px.

## Open questions

1. Should ppocr's one-pixel wiggles go too? That needs a 1 px tolerance on ppocr serving only: 36% fewer points, Hausdorff up to 1.43 px, 13 of 572 crop boxes move, 9 baselines lose more than 1 px. Alternatively, accept them and thin the handles in the editor display.
2. Should the union merge's slits be fixed (in `_close_gaps`) on the same branch, or separately?
3. Should there be a one-off backfill of stored kraken and merged lines on prod? Prod is mostly clean, but merged lines there were not sampled.

## Built (branch seg/tidy-rings, nomikos-inference 0.4.3)

The build plan above, with two decisions taken: ppocr serving tidies at **1 px**, every other call site at 0.5 px, and the union merge's slits are fixed in the same change.

Points before (`tables/measurements.md`, this study) and after (`tables/measurements_after_tidy.md`, the same pages through the new code; merges are built from the newly served lines):

| Source | Points median / p90 / max, before | after | Edges < 2 / 3 px, before | after | Turn < 5 deg, before | after |
|---|---|---|---|---|---|---|
| serving: ppocr | 42 / 63 / 64 | 24 / 48 / 63 | 1.9% / 8.8% | 0.1% / 2.3% | 10.4% | 10.1% |
| merge: envelope, neighbour lines | 116 / 206 / 282 | 34 / 55 / 148 | 6.8% / 16.2% | 0.2% / 1.1% | 66.3% | 6.5% |
| merge: envelope, split then rejoined | 64 / 118 / 148 | 29 / 49 / 76 | 4.1% / 10.3% | 0.0% / 0.6% | 51.9% | 7.0% |
| merge: union, neighbour lines | 42 / 82 / 117 | 36 / 63 / 104 | 1.1% / 3.4% | 0.5% / 1.5% | 7.2% | 5.7% |
| merge: union, split then rejoined | 34 / 63 / 80 | 29 / 50 / 78 | 0.9% / 3.0% | 0.0% / 0.6% | 11.2% | 6.9% |

**Union slits** (`scripts/slit_check.py`, `tables/slits.md`). `_fill_slits` closes the merged outline at 3 px (mitred) and fills only the inlets that run between two different pieces; a notch in one piece's own outline is left alone, and a bay sealed behind a filled mouth goes with it. Cracks 10 px deep or more: 81 of 360 neighbour unions before, 3 after (the 3 are inlets 3 to 3.5 px wide that drop just under 3 px only when the ring is rounded to whole pixels). Split-then-rejoined unions changed by the fill: 0 of 360. Depth is measured after opening away the hundredth-of-a-pixel hairlines a buffer round trip leaves along long edges; with those included, "depth" reads up to 1000 px.

**Limit.** Douglas-Peucker keeps a vertex where it split a long chord, so 27 of 7417 vertices on the test fixture (0.4%) stay within 0.5 px of the chord of their two neighbours after a 0.5 px tidy. The tests assert a fixed point (`tidy_ring(x) == x`) rather than "no vertex within the budget".

## Reproduce

From the worktree root, with the main venv's python:

```sh
PY=/Users/krishuagarwal/Desktop/Programming/python/nomikos/.venv/bin/python
S=docs/inference/point-density-study-2026-12-03
PYTHONPATH=$PWD $PY $S/scripts/run_segmenters.py /tmp/seg
docker exec nomikos-db-1 psql -U postgres -d kalamos_editor -Atc "select coalesce(json_agg(json_build_object('points',points,'baseline',baseline,'source',source,'part',part_id)),'[]') from lines" > /tmp/db_lines.json
PYTHONPATH=$PWD/nomikos:$PWD $PY $S/scripts/analyze.py /tmp/seg /tmp/db_lines.json $S/tables
PYTHONPATH=$PWD/nomikos:$PWD $PY $S/scripts/figures.py $S/tables/polygons.json $S/figures
PYTHONPATH=$PWD/nomikos:$PWD $PY $S/scripts/ppocr_attribution.py /tmp/seg
# After the build: crack check, and the test fixtures (from dumps made before the serving tidy)
PYTHONPATH=$PWD/nomikos:$PWD $PY $S/scripts/slit_check.py /tmp/seg
PYTHONPATH=$PWD/nomikos:$PWD $PY $S/scripts/build_tidy_fixture.py /tmp/seg
```

`tables/polygons.json` (3.5 MB) is regenerated by `analyze.py` and is not committed.
