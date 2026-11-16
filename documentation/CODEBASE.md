# Codebase reference

Technical reference for the tactile-map finger-tracking pipeline: what every file does, how data moves between them, the file formats a run produces, the settings that control behavior, and what has been measured so far.

- **Interactive diagram:** [`architecture.html`](architecture.html). Open it in a browser and click any box.
- **Reading the output data** (every file and column, how visits are counted, Google Sheets import): [`data/README.md`](../data/README.md). It's written for researchers, not developers.
- **Which map goes with which video:** [`png_reference_maps/README.md`](../png_reference_maps/README.md).

---

## 1. What the project does

Given a **video** of someone exploring a printed tactile map and the map's **floorplan PNG**, the pipeline:

1. Finds the printed map in each video frame, even when it's rotated, tilted in perspective, moved, partly covered by hands, or next to a decoy sheet. This is the **crop**: the map's 4 corners in the frame.
2. Tracks the index fingertip of up to two hands with MediaPipe, and maps each fingertip onto the PNG's own pixel coordinates.
3. Works out the map's rooms and symbols automatically from the PNG. It then times every visit to the paper, each room and each symbol; a visit counts if it lasts at least 1 second.
4. Saves the data files (3 CSVs, corner-motion JSON, map JSON, floorplan PNG, finger-path PNG and JSON) into a per-run folder.

Around the pipeline:

- `loop_pipeline.py` runs it on every video/map pair of the study, one after another.
- `google_sheets/import_run.gs` imports the run folders into a Google Sheet: one tab per run, with the three CSVs as three tables.

---

## 2. Quick start

```bash
# from the project folder
python run_pipeline.py mp4_user_data/S-19_Elevator.mp4 png_reference_maps/distractor_floorplan_E.png              # with a window
python run_pipeline.py mp4_user_data/S-19_Elevator.mp4 png_reference_maps/distractor_floorplan_E.png --no-display  # no window
python loop_pipeline.py                                                     # every video/map pair, one after another
python edge_tracing.py png_reference_maps/distractor_floorplan_E.png        # inspect line tracing
python symbol_identification.py png_reference_maps/distractor_floorplan_E.png   # inspect symbol names
python units.py png_reference_maps/distractor_floorplan_E.png               # each room's size in inches
python label_symbols.py png_reference_maps/distractor_floorplan_E.png       # optional extra boxes
python dashboard.py "data/<run folder>/dashboard.json"                      # rebuild an old run's dashboard
```

Videos live in `mp4_user_data/` and maps in `png_reference_maps/`. The videos are too large for git, so copy them in from the lab's Drive.

| Option | Meaning |
|---|---|
| `--no-display` | No window; runs start to finish unattended. |
| `--data-dir PATH` | Where run folders are created. Default: `data/` next to the code. |

**Getting the results into Google Sheets:** see §5, `google_sheets/import_run.gs`, or the step-by-step guide in [`data/README.md`](../data/README.md#1-quick-start-open-the-data-in-google-sheets).

**Keys while the video plays**

| Key | Action |
|---|---|
| `c` | Show / hide the on-screen list of every command (a "Press c" hint is always in the top-right corner) |
| Space | Stop the video and drag the crop's corners by hand (`manual_crop.py`) |
| `i` | Step-by-step instructions for using the script (top left, below any banner) |
| `t` | Live list of every timer and its time so far, each followed by its Left (L) and Right (R) index finger times (green = running). First row: the **Video Timer**, how far into the video the current frame is (`timing.VideoTimer`; not a map timer, so not in the CSVs). The bottom bar also shows it as `video:` |
| `f` | Trails, room outlines and symbol boxes on the video |
| `l` / `r` | While `f` is on: turn the left / right finger's trail on or off |
| `e` | Paper-edge debug view: paper mask, search window, edges colored by side |
| `w` | Edge-tracing view, inside the crop only |
| `[` / `]` | Slower / faster display. Every frame is still processed. |
| `q` | Stop, save everything, quit |

**Requirements:** Python with `opencv-python` (or `opencv-contrib-python`), `mediapipe` and `numpy`, plus `hand_landmarker.task` in the project folder.

> **Windows:** if Controlled Folder Access (ransomware protection) is on, it blocks `python.exe` and `git.exe` from writing inside `Documents`. Python then reports a misleading `FileNotFoundError: No such file or directory` when creating the run folder. To fix it, allow both under **Windows Security → Ransomware protection → Allow an app → Recently blocked apps**.

---

## 3. Folder layout

```
tactile_maps_user_data_automation/
├── run_pipeline.py        entry point: one video + one map
├── loop_pipeline.py       runs run_pipeline.py on every video/map pair of the study
├── auto_crop.py           crop running order (steps 2–21 each frame)
├── paper_locator.py       auto-crop part 1 (steps 1–8)
├── corner_fitting.py      auto-crop part 2 (steps 9–17)
├── crop_checker.py        checks + backups (steps 14, 18, 19, 21)
├── paper_model.py         this video's paper color → what's covering the page
├── edge_tracing.py        printed-line tracing (PNG + frames)
├── room_tracking.py       rooms from the PNG
├── symbol_identification.py   finds, recognizes and names each symbol
├── finger_tracking.py     fingertips (steps 22–24)
├── timing.py              enter/exit timers (step 25)
├── data_export.py         the run's CSV / JSON data files (step 26)
├── units.py               map pixels → inches
├── manual_crop.py         Space-key corner dragging + video window
├── label_symbols.py       optional: hand-drawn extra boxes
├── dashboard.py           standalone: rebuilds old runs' HTML dashboards
├── benchmark.py           crop tracker test set: run it after any auto-crop change
├── flag_runs.py           lists runs in data/ that need a second look (data/flagged_runs.csv)
├── place_corners.py       place the map's corners by hand once per video (manual_corners.json)
├── benchmark/             10 random videos, 80 frames, their true corners, past runs
├── hand_landmarker.task   MediaPipe model
├── legends/               symbol legend: symbol_legend.json + symbols/<code>.png (one page per symbol)
├── google_sheets/
│   └── import_run.gs      Google Apps Script: import run folders into a Sheet
├── png_reference_maps/    every floorplan PNG + README (video → map matching)
├── mp4_user_data/         session videos S-<N>_<Referent>.mp4   [not in git: too large]
├── data/                  one folder per run + README.md (how to read the data)
└── documentation/         CODEBASE.md, architecture.html
```

---

## 4. Architecture

The pipeline runs in 8 layers, top to bottom. Layers 4–6 repeat for every video frame.

```
1 Inputs          map PNG · video · hand_landmarker.task · (<map>.symbols.json)
                         │
2 Start           run_pipeline.py ── creates data/<date_time>__<map>__<video>/
                         │
3 Know the map    paper_locator.ReferenceMap ◄── edge_tracing (PNG lines → graph)
  (once)                 │              ◄── room_tracking (rooms, symbols)
                         └─► map.json
   ┌──────────────── every frame ────────────────────────────────────────┐
4  │ auto_crop.py ─ calls ─► edge_tracing (ink inside crop + 35%)        │
   │      │                  paper_locator (steps 2–8, scoring rubric)   │
   │      │                  corner_fitting (steps 9–17, ICP, shift)     │
   │      │                  crop_checker (14, 18, 19, 21)               │
   │      │                  paper_model (what covers the page)          │
   │      │ ◄── manual_crop.py (Space)                                   │
   │      ▼ 4 corners                                                    │
5  │ finger_tracking.py ◄── hand_landmarker.task ─► session log, trails  │
   │      ▼ fingertips (PNG px, on_paper)                                │
6  │ timing.py ◄── RoomMap (room pixels, symbol boxes), extra boxes      │
   └─────────────────────────────────────────────────────────────────────┘
7 Results         data_export.py ─► summary.csv, room_order.csv, corner_motion.csv, corner_motion.json, ...
8 Run folder      all 8 files in data/<date_time>__<map>__<video>/
                         │
  Outside a run   loop_pipeline.py ── runs layers 2–8 once per video/map pair
                  google_sheets/import_run.gs ◄── run folders' CSVs ─► one Sheet tab per run
```

**Dependency rules**

- `edge_tracing.py` imports nothing from the crop code. Callers can pass it a region to stay inside: the crop once the map is locked, or nothing before that.
- `paper_locator.py` (File 1) has no dependency on `corner_fitting.py` (File 2); File 2 imports File 1. `auto_crop.py` imports both, so the running order lives in one place.
- `run_pipeline.py` is the only file that touches the window, the keyboard, or the run folder (`data_export.py` writes into the folder it's handed).
- `loop_pipeline.py` imports nothing from the pipeline. It starts `run_pipeline.py` as a separate process per pair, so one crashed run doesn't stop the batch.
- `google_sheets/import_run.gs` only reads the CSVs. Changing it never changes the data format, and changing a CSV's columns needs no change to it, because it takes whatever header each CSV has.

---

## 5. Module reference

### `run_pipeline.py`: entry point

Creates the run folder and builds the `ReferenceMap`, which writes `map.json`. It then loops over frames: `AutoCrop.update` → `FingerTracker.update` → `Timing.step`. In display mode it draws the crop, the overlays and a status bar. At the end it writes the 8 output files (`data_export.save_data_files` plus `finger_paths.png`).

| Function | Purpose |
|---|---|
| `run(video, map, data_dir, display)` | Whole run; returns the run folder |
| `make_run_dir`, `previous_map_json` | Run folder naming; carry hand-edited names over from the last run of the same map |
| `draw_crop`, `draw_regions`, `banner` | Live-window drawing |

### `paper_locator.py`: auto-crop part 1, steps 1–8

| Step | Function | What it does |
|---|---|---|
| 1 | `ReferenceMap(path, json_path, names_from)` | Loads the PNG, compositing transparency onto white. Traces it, detects rooms and symbols, and writes `map.json`. Precomputes scoring tables: per-class distance transforms, plus nearest walls-and-symbols pixel lookups for ICP. All of them leave out the hatched / dotted areas (`texture`). |
| 1 | `texture_region(trace)` | The PNG's hatched and dotted areas: wherever ink covers > 11% of a 41 px window, areas ≥ 4000 px, pulled 12 px back off the walls around them. The camera sees these as a gray smear, never as the PNG's fine lines, so scoring and ICP ignore them (§7.1). Found from each PNG, so a new map design needs no setup. |
| 2 | `paper_mask` / `ink_border_mask` | Otsu brightness split minus colorful (skin) pixels; fallback: everything darker than gray 180. (Pale skin passes this mask; `paper_model.PaperModel.sheet_mask` is the stricter, per-video one.) |
| 3 | `paper_blob_quads(frame, mask_fn)`, `traced_map_quads` | Starting outlines from paper blobs (from any paper mask), and from clusters of traced walls (needs no paper edge) |
| 4 | `orientations`, `alignment_score` | 4 corner labelings per outline; the scoring rubric (§7.1) |
| 6 | `search_window` | Last frame's crop grown 35% |
| 7 | `candidate_blobs` | Up to 3 separate paper blobs in the window, nearest first |
| 8 | `classify_segments` | Each straight paper edge assigned to top/right/bottom/left (±20°, nearest line) |
| — | `draw_paper_debug` | The `e` overlay |

### `corner_fitting.py`: auto-crop part 2, steps 9–17

| Step | Function | What it does |
|---|---|---|
| 9 | `weighted_points` | Points every 4 px along a segment; loose angle match → fewer points (min 15%) |
| 10 | `fit_side_line` | Huber line fit, drop outliers beyond median + 4×MAD, refit |
| 12 | `fit_quad` | Canny + Hough on a mask → sides → intersections → 4 corners. With only 3 sides seen (one under the arms), `complete_side` puts the 4th back, keeping last frame's crop's proportions. |
| 12 | `fit_quad_options` | Before the first lock: the 4-side fit, plus the hidden or least-supported side (often a sleeve or head lying across the real edge) completed from the PNG's shape at 0.85×, 1× and 1.15× the distance, since perspective shortens the far side. The score picks. |
| 13 | `refine_with_traced_lines` | ICP: PNG walls+symbols onto traced frame ink, RANSAC homography, radius 14→4 px (§7.2) |
| 13 | `shift_candidates` | FFT cross-correlation over ±35% shifts → restart points when the crop slipped (§7.4) |
| 15 | `snap_corners` | `cornerSubPix`; ignored if it moves a corner > 8 px |
| 16 | `keep_if_stationary` | ≥ 2 corners within 2 px of last frame → keep last frame's crop |
| 17 | `pick_best`, `smooth` | Highest score ≥ threshold; 65% new / 35% old |

Step 11 was removed: it reused a side's line from an earlier frame when that side looked hidden.

### `crop_checker.py`: steps 14, 18, 19, 21

| Function | What it does |
|---|---|
| `check_quad` | Corners within 25° of square; aspect within 35% of the PNG's; area ≥ 3% of the frame; corners ≤ 20 px off-frame (finding the map) or ≥ 35% of the map in the frame (tracking, `partial=True`); when trusted, no corner jumps > 8% of the frame diagonal |
| `outline_agreement` | Share of 160 edge samples where the image is ≥ 25 gray levels brighter 8 px inside the crop than 8 px outside. A crop needs ≥ 0.65 (§7.3). |
| `PngBackup.locate` | SIFT/ORB vs the PNG near the last crop. MAGSAC homography with ≥ 14 inliers, ≤ 3 px error and ≥ 3.5% coverage. When trusted, the area must be within 0.65–1.55× last frame's. Then score ≥ 0.35 plus the outline check. |
| `FlowBackup.remember` / `locate` | Pyramidal LK flow on ≤ 700 paper points, forward-backward error < 1.5 px, homography error < 2 px. Points are only picked when the backup runs. |
| `correct_outlier_corner` | If 3 corners moved ≤ 6 px and 1 moved ≥ 18 px (and ≥ 3× the others), the odd one is predicted from the other three |
| `corner_visible` | Local Otsu split around a corner; the bright side must be paper-colored |

### `auto_crop.py`: running order, steps 2–21 each frame

`AutoCrop.update(frame, i)`:

1. **Not found yet:** trace the whole frame; every 10 frames run `locate`. Paper blobs come from `paper_mask` and from the paper color (`PaperModel.from_frame`, which keeps pale arms out of the blobs); each blob gives `fit_quad_options`. The best 3 pre-scored candidates each get a one-off paper model from their own pixels (`PaperModel.from_crop`), so hands on the real map don't sink its score. Locking needs a score ≥ 0.60 and the outline check.
2. **Locked:** trace inside the last crop grown 35%, then `_see`: the video's paper model finds what covers the page, and the traced ink on and along it is dropped. **Candidate A** is the last crop refined by ICP.
3. If A scores below 0.60, add **candidates B**: each blob's `fit_quad` (blobs from `paper_mask` and from the paper model's `sheet_mask`), or the ink-border fallback if no blob works, then snap and ICP.
4. Every candidate goes through `check_quad` + `judge` (outline check, then the rubric, which only expects lines where the page isn't covered). The outline check needs paper/desk contrast, which isn't there where the map lies on the other sheet or under a sleeve, so a crop that fails it still counts if either (a) the edge points that can be judged pass and the lines score ≥ 0.60, or (b) while tracking, the lines score ≥ 0.75 and no corner moved more than 2% of the frame diagonal. On the benchmark frames, 463 deliberately wrong crops (shifted by a room, refined, rescored) scored at most 0.72, all ≥ 129 px off, so neither rule lets one through. This is what kept the S-15 videos, where the map overlaps the decoy, from ever confirming a crop. The best one scoring ≥ 0.40 wins; then `keep_if_stationary`, then `smooth`. Every 15 confirmed frames scoring ≥ 0.60, the paper model learns from the crop (it follows the lighting).
5. **Nothing passed:** every 3 frames, `_realign` (shift search + ICP); then the PNG backup; then the flow backup; otherwise hold the crop.
6. **Page partly out of frame.** The map must first be found with all 4 corners in view. After that the page may slide partly off the frame: the crop still has 4 corners, and those outside the frame (coordinates below 0 or past the frame size) are placed by the printed lines (`refine_with_traced_lines`), the remaining paper edges (a side along the frame border has no edge, so `complete_side` puts it back) or the backups. `check_quad(..., partial=True)` accepts this while ≥ 35% of the map is in the frame; the outline check skips edge points off the frame, and the line score only expects printed lines on the part of the map in the frame. The debug video shows an off-screen corner as a hollow red ring on the frame's edge.
7. Once found, the crop is **never dropped**: until the end of the video there is always a crop, confirmed or held. While held, a whole-frame `locate` runs every 10 frames, so a paper that was turned or slid under the hands is found again. Whether the participant touches the map is then decided by the fingertips alone.
8. `correct_outlier_corner`, then `corner_visible`.

**Source labels** (logged per frame): `searching`, `found`, `lines` (candidate A), `edges` (candidate B), `realigned`, `PNG`, `flow`, `held`, `manual`. (`lost` / `recovered` appear only in runs from before the map-left-the-frame change.)

### `paper_model.py`: what covers the page

Every video differs in lighting, skin tone, sleeves, watches, rings, bottles and phones, so nothing here is tuned per participant. Instead, the paper's own color is learned from each video, and anything on the page that isn't that color is an occluder.

| Function | What it does |
|---|---|
| `PaperModel.maybe_learn` | Every 15 confirmed frames scoring ≥ 0.60: the crop's non-ink pixels, brightest half, trimmed to 3×MAD; their LAB median lightness and a*/b* mean and spread are blended in (25% new) |
| `PaperModel.from_crop` / `from_frame` | One-off models before the first lock: from one candidate crop, or from the brightest pixels `paper_mask` accepts in the whole frame (every sheet is the same paper) |
| `paper_pixels` | Paper = a*/b* within 3.5σ of the paper's color (σ never below 1.5) and lightness ≥ min(median − 5σ, 70% of it). Skin is told apart by a*: paper measured 126–128, even very pale skin 138–142. Dark sleeves and shadows fail the lightness test. |
| `sheet_mask` | `paper_pixels` cleaned into whole sheets, for blob finding |
| `visible` | 0 where something covers the page, plus an 8 px margin (a hand's outline and the shadow along it trace as long "walls"). Occluders are the non-paper areas left after an opening with an 11 px disc, which removes the thin printed strokes. Computed at half resolution (~12 ms). |
| `clean_ink`, `covered` | Traced ink minus the occluded areas; the share of the crop that's covered |

### `benchmark.py`: the crop tracker's test set

`python benchmark.py run --tag NAME` runs auto-crop over the 10 benchmark videos and reports corner error on the 80 labeled frames, plus whole-video health (share of frames tracked, first lock, longest unconfirmed gap, ms per frame). `--quick` tracks only the 6 s before each labeled frame. `compare A B` puts two runs side by side; `label --from NAME` opens the corner editor to check or fix labels. Set `BENCH_CODE` to a folder to benchmark a modified copy of the pipeline. Labels are `checked` (exact), `rough` (placed by eye, within ~25 px) or `absent`.

### `edge_tracing.py`: line tracing

| Function | What it does |
|---|---|
| `ink_mask(gray, region=None)` | Morphological black-hat (9 px), threshold 30. With a region, only that polygon's pixels are processed. |
| `ink_classes` | Per-pixel class by mark size: dot ≤ 12 px, wall ≥ 80 px, symbol in between |
| `trace_segments`, `merge_segments` | Hough on walls; merge segments within 3°, 4 px offset and 8 px gap |
| `build_line_graph` | Nodes at line ends, corners and T-junctions (8 px tolerance); edges with length and angle |
| `Trace(gray, region=…)` | All of the above; `symbol_marks()`, `to_json()` |
| `load_image`, `classify_shape`, `draw_trace` | Transparent PNGs onto white; rough shape labels (room_tracking's legacy symbols only); the `w` overlay (symbols boxed, unnamed: names come from symbol_identification) |
| CLI `main` | `<name>.lines.json` + `.lines.png` + a per-symbol listing |

On video frames the wall threshold is 40 px, since the map is smaller in the frame than in the PNG.

### `room_tracking.py`: rooms and symbols

| Function | What it does |
|---|---|
| `detect_rooms(walls)` | Seal doorways by thickening the walls, take enclosed white areas as seeds, then grow the seeds back to the walls (nearest seed), giving a label image + polygons |
| `choose_gap(walls)` | Tries 16 sealing widths (1.5–9% of the map); picks the smallest with the most common room count |
| `detect_symbols(trace, labels)` | No longer called: `symbol_identification.detect_symbols` builds the symbols section instead |
| `RoomMap` | Rasterizes the saved polygons; `room_at(x, y)` is one array lookup; `draw()` → `rooms.png` |

### `symbol_identification.py`: symbol names

| Function | What it does |
|---|---|
| `texture_mask`, `hatching` | Area texture, found first so it's never taken for a symbol: solid dots and dashes (dot class, minus hollow rings) and hatching (thin straight diagonal strokes, ≥ 5 at one angle; bold hatching is looked for in the walls too) |
| `room_walls(trace)` | The walls without bold hatching. `paper_locator` finds the rooms with these, or a hatched room is cut into strips by its hatch lines |
| `find_wall_symbols(trace)` | Symbols drawn on a wall, which edge tracing counts as wall. Erases every straight wall run ≥ 45 px (morphological opening, horizontal and vertical); leftovers 10–80 px across are symbols. Also picks up hollow rings small enough to be classed as dots. |
| `find_wall_gaps(trace)` | Doorways: along each wall line (long runs at the same x or y), a stretch with no ink 10–70 px long |
| `merge_doorways` | A gap and the wall symbols within 20 px of it are one door (two ticks either side of a gap, four circles around one). The merged door is recognized as a whole; a gap with no symbol is legend #14. |
| `find_symbols(trace)` | Those plus the free-standing symbol marks (`symbol_marks`: edge tracing's symbol class minus the texture), with overlapping ones merged |
| `normalize`, `thin` | Ink → 1 px centre lines (Zhang-Suen) → scaled into a 48×48 box, proportions kept |
| `load_legend` | Reads `legends/symbol_legend.json` and cuts each entry's templates out of its page `legends/symbols/<code>.png` (the symbol printed twice, regular and small): free symbols from inside each square frame (`frame_cells`), wall symbols from the room outline's top and right walls (`wall_cells` / `top_wall_marks`: the mark with the wall under it, as a doorway on a map is cut out; marks touching a corner are skipped), area patterns as `texture_features`. #5 (Stair) has no page yet and is still cropped from `symbol_legend_1.png` (`box`). |
| `recognize(ink, box, on_wall, wall_vertical)` | Chamfer distance to every legend template. Free-standing: upright, other turns + `ROTATION_PENALTY` (1 px), since orientation changes meaning (#2 vs #12). On a wall: turned so the wall is horizontal, as the legend draws it (`wall_is_vertical`), both ways round. The best wins if ≤ `MATCH_MAX` (1.5 px); otherwise `legend_id` None, "Unknown symbol". Doorways are matched with the wall stubs inside them. |
| `name_symbols`, `legend_name` | Name = `<referent> #<legend id>` ("Elevator #11"); `<map>.legend.json` (`{"<id>": "name"}`) renames entries per map. Repeated names are numbered in reading order: "Elevator #11 (1)". |
| `room_patterns`, `texture_features`, `recognize_texture` | Every textured room's area pattern: the share of its texture that is dots / dashes / lines, how many dots have their nearest neighbour straight across (rows) vs diagonal, how thick the lines are; nearest legend pattern page wins if within `AREA_MATCH_MAX` (0.5). `paper_locator` stores it on the room as `pattern`, so the room is labeled "Corridor #26", "Dangerous / Inaccessible area #25". `corridor_id` is the room with a Corridor pattern. |
| `detect_symbols(trace, labels, map_path)` | The "symbols" section of `map.json`: each symbol + 6 px padding, tagged with its room. A symbol on a wall is an entrance: `entrance`, `entrance_to` (the rooms touching it, minus the corridor) and `entrance_zone` (the mark + 18 px) |
| `restore_auto_names` | After `paper_locator` carries names over from the last run, puts back the generated name wherever the old one was never edited, or predates the legend (no `legend_id`) |
| `SymbolTimer`, `SymbolTiming` | `timing.Timing` with symbol timers that also record `symbol`. Entrance symbols get type `"entrance"` and are timed over their `entrance_zone` |
| CLI `main` | Prints every symbol's name, legend description and match distance, and every room's pattern; saves `<map>.symbols.png` |

Checked on map E (20 symbols, 10 on walls; corridor #28: all correct) and map Stair (corridor #26 dashed line and hatched room #25 correct; 17 of 19 symbols: the star on a doorway wall is "Unknown symbol" and the circle-with-slash on a wall comes out Toilet #1, since free symbols placed on walls are only compared as wall marks). Patterns #27 and #29, and the door marks #13–#19 one at a time, were checked by putting them into map E. To add a symbol, add its page to `legends/symbols/` and an entry (ID, code, referent, description, placement, image) to `legends/symbol_legend.json`. No shape is hard-coded.

### `finger_tracking.py`: steps 22–24

| Function | What it does |
|---|---|
| `hand_crop` | Paper bounding box + 22% / 30% margins, upscaled ≤ 2.5× (≈ 1280 px cap) |
| `FingerTracker.update` | MediaPipe (2 hands, VIDEO mode) → landmark 8 → frame px → PNG px through this frame's homography. Sets `on_paper`; ignores tips > 50% off the map; appends the session-log record. |
| `match_hands`, `label_hands`, `HandTrack` | Joint two-hand wrist matching (max jump 200 px), Left/Right from a fading, confidence-weighted memory of MediaPipe's labels |
| `draw_trails` | Trails on the PNG or warped onto the video; they break at gaps and jumps > 140 px. Each hand has its own gradient, light → dark on one global clock shared by both hands (a point's shade = how far its time falls between the first and last moment either hand was on the map, so matching shades = the same moment, e.g. one hand anchoring while the other explores; `FingerTracker.path_times`): left light green → orange → deep red, right light pink → blue → deep purple (`TRAIL_GRADIENTS`, blended in Lab by `trail_colors`), with a green dot where it starts and a red dot where it ends, lettered L / R (`TRAIL_START_DOT`, `TRAIL_END_DOT`) |

### `timing.py`: step 25

| Item | Detail |
|---|---|
| Timers | `On paper` (`InteractionTimer`: runs while any fingertip is on the map, pauses the first frame none is; no grace, no minimum); one per room (`RoomMap.room_at`); one per symbol (bbox); one per extra box |
| Visit rules (rooms, symbols) | Starts when any fingertip is inside. Ends after 0.4 s with none inside, at the last moment one was inside. Two hands count as one visit. ≥ 1 s = visit, shorter = brush. |
| Status | `visited` (≥ 1 visit), `brushed` (touched, no visit), `missed` (never touched) |
| `sequence()` | Every visit in time order: the path through the rooms |
| `load_manual_boxes` | Reads `<map>.symbols.json`; files without `"space": "png"` are rotated back from the old 180° convention |

### `data_export.py`: step 26

Called once at the end of a run by `run_pipeline.py`, after `timing.finish()`. Every CSV is one plain table (header row, then data), so it opens directly in Sheets or Excel. Times are plain seconds (`12.34`), because Sheets reads `M:SS.ss` as a time of day. The column-by-column meaning, written for researchers, is in [`data/README.md`](../data/README.md#4-file-by-file).

| Function | What it does |
|---|---|
| `save_data_files(run_dir, timing, ref, tracker, corner_motion, fps)` | Writes `summary.csv`, `room_order.csv`, `corner_motion.csv`, `corner_motion.json`, `finger_positions.json`, `tracking_quality.json` and copies the PNG to `floorplan.png` |
| `tracking_quality(tracker, fps)` | `"status": "check"` when the map was never found, < 70% of frames after it was found had a confirmed crop, or the crop went unconfirmed for > 10 s at a stretch (with the reasons, first-found time and per-source frame counts); else `"ok"`. The run prints `CHECK THIS RUN BY HAND` when flagged. |
| `summary_rows` | `Entire map` row (Room Time = `InteractionTimer`), then one row per room, then one per symbol not used as a room label (mostly entrances) |
| `order_rows` | Every room visit sorted by entry time, revisits included |
| `room_labels(room_map)` | `"<symbol(s)> (<room name>)"`: free-standing symbols inside the room, else entrance symbols leading in, else the corridor pattern. Shared with the live timer list (`t`) |
| `CornerMotion.update / rows / to_json` | Samples the 4 crop corners `CORNER_SAMPLES_PER_SECOND` times a second; stores each corner's whole-pixel `(dx, dy)` since the previous sample; `None` while the map is out of the frame and for the first sample after it returns |
| `finger_positions(tracker)` | One record per frame from `FingerTracker.session_log`: `frame`, `t_ms`, `Left`/`Right` as `[map_x, map_y]` or `null` |
| `seconds(ms)` / `clock(ms)` | Seconds with 2 decimals, for the CSVs / `M:SS.ss`, for the live window only |

### `units.py`: pixels → inches

Every map is printed on US Letter, so the PNG's long side is 11 in and its short side 8.5 in; one scale per axis converts any PNG distance. That's exactly 96 px/in for the 816 × 1056 floorplans. `PixelsToInches(w, h)` provides `point`, `size` and `bbox_size`. It's used by `paper_locator` (each room's `size_in`, plus `page_in` and `px_per_inch` in `map.json`) and by `data_export` (*Room Dimensions*). `python units.py map.png` prints each room's size.

### `loop_pipeline.py`: batch runner

Runs `run_pipeline.py` (with a window) on every pair in its `PAIRS` list, one after another, each as its own process. The list holds all 180 sessions: 20 participants × 9 referents.

| Item | Detail |
|---|---|
| `PAIRS` | `(video, map)` file names. The map for `S-<N>_<Referent>.mp4` is the symbol participant N chose for that referent (Results sheet, column B) → `distractor_floorplan_<symbol>.png`. Special cases and open assumptions are listed in the file's header comment and in `png_reference_maps/README.md`. |
| Missing files | A pair whose video or map isn't on disk is skipped and listed at the end, so the batch can run while videos are still downloading |
| Failures | A run that exits with an error is listed at the end; the batch continues |
| Ctrl+C | Stops the batch; the run in progress isn't saved (only its `map.json` exists) |
| Runs to check | At the end, every run written by this batch whose `tracking_quality.json` says `check` is listed with its reasons |

Re-running creates new run folders next to the old ones; nothing is overwritten.

### `google_sheets/import_run.gs`: Google Sheets importer

A Google Apps Script pasted into a Sheet (**Extensions → Apps Script**). It adds a **Tactile Maps → Import run CSVs...** menu. The dialog takes the whole `data/` folder, one run folder, or loose CSV files, and makes **one tab per run**, named `<map> - <video>`. The run's `summary.csv`, `room_order.csv` and `corner_motion.csv` are laid side by side on that tab (columns A–F, H–J, L–U), each converted to a Google Sheets **table**. It doesn't change the CSVs or add columns; the tab name says which run it is.

| Function | What it does |
|---|---|
| `onOpen`, `showImportDialog` | The menu and the file-picker dialog (`DIALOG_HTML`) |
| dialog script | Groups the picked CSVs by the folder they're in (= run), skips runs with only an old-format `data.csv`, reads the files, and calls `importRun` **once per run**, oldest first. This keeps each call far below Apps Script's 6-minute limit, and the newest run of a map + video wins its tab. Shows progress and a final report. |
| `importRun(run, files)` | Fresh tab in the old tab's place (or in name order), writes each CSV with `toValues` (numbers as numbers, text columns formatted as plain text so `"(8.5, 11)"` isn't reinterpreted), then `makeTables` |
| `makeTables` | One `addTable` request per CSV through the **Google Sheets API advanced service**, which must be added under **Services** in the Apps Script editor. Without it, or if the API refuses, the ranges are striped instead and the dialog shows the reason. |
| `finishImport` | Deletes the blank `Sheet1` a new spreadsheet starts with |
| `tabLabel`, `apiName` | `<date_time>__<map>__<video>` → `"<map> - <video>"`; table names like `Summary_distractor_floorplan_E_S_19_Elevator` |

Pitfalls found while building it:

- The dialog's status line must not be a global named `status`. That's `window.status`, which only holds strings, so every message would silently vanish.
- `PERMISSION_DENIED ... reading from storage` means several Google accounts are signed in. `google.script.run` uses the browser's default account; use a window signed in to one account.

### `dashboard.py`: not called by a run (rebuilds dashboards from older runs' `dashboard.json`)

| Function | What it does |
|---|---|
| `save_dashboard_data` | Closes open visits, writes `dashboard.json`, and prints a per-box summary |
| `build_dashboard` | Self-contained `dashboard.html` (map + data embedded, works offline, light and dark mode) |
| CLI `main` | Rebuilds the HTML from a saved `dashboard.json`; finds the PNG via `map_path` |

The dashboard has summary tiles; the map with rooms and symbols colored by status plus both hands' paths, with a time slider and Play; a table; an enter/exit timeline (with rows for crop reliability and time on paper); and the visit order.

### `manual_crop.py`

`adjust_corners` freezes the frame, overlays the PNG on the crop, labels the corners TL/TR/BR/BL, and makes the nearest corner follow the mouse. Space or Enter accepts (`AutoCrop.reset`), Esc cancels, `q` quits. `VideoWindow` letterboxes the frame to the window size and maps clicks back to frame pixels.

### `label_symbols.py` (optional)

Press `s`/`r` to start a symbol or room box, click two corners, type a name, then Enter. `u` undoes, `d` saves `<map>.symbols.json` in PNG orientation.

---

## 6. Data formats

All map coordinates are the **PNG's own pixels, in the PNG's own orientation** (`(0, 0)` = top-left). Frame coordinates are video pixels. Times are video time: seconds in the CSVs, milliseconds (`t_ms`) in the JSON.

The researcher-facing description of every file a run saves is [`data/README.md`](../data/README.md). This section is the compact developer version.

### The run folder

`data/<YYYY-MM-DD_HH-MM-SS>__<map stem>__<video stem>/`, with the processing time first so folders sort chronologically. `map.json` is written at the start; everything else at the end. A folder holding only `map.json` is a run in progress, or one that crashed or was interrupted.

### The three CSVs (`data_export.py`)

```
summary.csv        Room Symbol, Room Symbol Visits, Room Symbol Time, Room Symbol Time (Left), (Right),
                   Entrance Symbol, Entrance Symbol Visits, Entrance Symbol Time, Entrance Symbol Time (Left), (Right),
                   Room Visits, Room Time, Room Time (Left), (Right), Room Dimensions
room_order.csv     Order, Time Entered (s), Time Exited (s), Total Time (s)
corner_motion.csv  Frame #, Timestamp (s), TL dx, TL dy, TR dx, TR dy, BR dx, BR dy, BL dx, BL dy,
                   Left Index (x, y), Right Index (x, y), Left Index dx, Left Index dy, Right Index dx, Right Index dy
```

- **`summary.csv` rows:** `Entire map` (Room Time = the main timer; dimensions = the sheet), then one row per room: its own symbol(s) (or its area pattern, timed by the room's timer) labeled `"<symbol> (<room>)"`, the entrance symbol(s) leading into it, and the room itself, each with its own visits and time; then any symbol that belongs to no room. Columns that don't apply to a row are blank, not 0. Times in seconds.
- **`room_order.csv`:** room visits only (≥ 1 s), sorted by entry time. Rows can overlap in time when the two hands are in different rooms.
- **`corner_motion.csv`:** blank corner cells mean the map hadn't been found yet, or it's the first sample after it was. The fingertip columns are in map pixels; a blank `dx, dy` means that hand wasn't seen on this sample or the one before.
- **(Left) / (Right) columns:** `Timing.hand_timers` runs every timer a second time per hand, with the same rules, seeing only that hand's fingertip. Left + Right can exceed the combined time (both fingers in one room count once there).

Before the October 2026 split, runs wrote a single `data.csv` holding all three tables side by side, with times as `M:SS.ss` and the corners in one cell. The Sheets importer skips those runs.

### `finger_positions.json` / `corner_motion.json`

```jsonc
[{"frame": 1501, "t_ms": 50083, "Left": [664.0, 445.4], "Right": null}, ...]   // one record per frame, map px
{"TL": [null, [0, -2], [0, 0], ...], "TR": [...], "BR": [...], "BL": [...]}       // one [dx, dy] per corner_motion.csv row
```

### `map.json`

```jsonc
{
  "width": 816, "height": 1056, "image": "distractor_floorplan_E.png",
  "ink": {"dot_px": 32761, "symbol_px": 3424, "wall_px": 21170},
  "lines": {
    "nodes": [{"id": 0, "x": 56.5, "y": 34.5, "degree": 2}],
    "edges": [{"id": 0, "from": 0, "to": 1, "length": 133.5, "angle": 90.1}]
  },
  "border": [[54.0, 34.0], [759.0, 34.0], [759.0, 1002.0], [54.0, 1002.0]],
  "room_gap_px": 33,
  "rooms":   [{"id": 1, "name": "Room 1", "area_px": 27043, "centroid": [159.7, 102.0],
               "bbox": [57, 37, 265, 168], "polygon": [[x, y], ...], "size_in": [2.17, 1.36]},
              {"id": 6, "name": "Room 6", ..., "pattern": {"legend_id": 28, "name": "Corridor #28",
               "referent": "Corridor", "description": "Horizontal dots"}}],
  "symbols": [{"id": 1, "name": "Stairs #5", "auto_name": "Stairs #5", "legend_id": 5,
               "referent": "Stairs", "description": "Lines in a step-like pattern",
               "rotation": 0, "match": 0.25, "on_wall": false,
               "room": 1, "bbox": [130, 73, 190, 133]},
              {"id": 12, "name": "Toilet #4", "legend_id": 4, "referent": "Toilet",
               "description": "Print letter \"B\"", "rotation": 270, "on_wall": true, "room": null,
               "bbox": [244, 521, 288, 557], "entrance": true, "entrance_to": [7],
               "entrance_zone": [232, 509, 300, 569]}]
}
```

Renaming a room or symbol here carries over to the next run of the same map; names are matched by id. A symbol name that was never edited (`name` equals `auto_name`) is regenerated instead.

### `frame_lines.json` (no longer written by a run)

Same graph format, traced inside the crop of the frame where the map was first found. Each node also has `map_x`/`map_y`, so it can be compared with `map.json` directly. Extra fields: `frame_index`, `crop` (4 corners), and `alignment` (the score breakdown, per class: precision, recall, F).

### `session.json` (one record per frame; no longer written to disk, kept in memory as `FingerTracker.session_log`)

```jsonc
{"frame": 631, "t_ms": 21054, "page_source": "lines", "page_score": 0.94,
 "corners": [[x, y], [x, y], [x, y], [x, y]],
 "Left":  {"hand": "Left", "frame_x": 0, "frame_y": 0, "map_x": 0, "map_y": 0,
           "on_paper": true, "mediapipe_label": "Left"},
 "Right": null}
```

### `dashboard.json` (no longer written by a run)

```jsonc
{
  "video": "...", "map": "...", "map_path": "...", "coordinate_space": "png",
  "ref_w": 816, "ref_h": 1056, "fps": 29.97, "duration_ms": 112612,
  "frames": 3375, "frames_with_hand": 0, "min_visit_ms": 1000,
  "paper": { /* summary, see below */ },
  "boxes": {"Room 1": {
      "type": "room", "polygon": [[x, y]], "room": null,
      "status": "visited", "touched": true, "missed": false,
      "visits": 2, "brushes": 1, "total_ms": 7274, "longest_ms": 5400,
      "first_enter_ms": 25300,
      "events": [{"enter_ms": 25300, "exit_ms": 30700, "duration_ms": 5400, "hands": ["Left", "Right"]}]}},
  "sequence": [{"name": "Room 6", "type": "room", "enter_ms": 23900, "exit_ms": 25300,
                "duration_ms": 1400, "hands": ["Left", "Right"]}],
  "page_source": ["searching", "...", "lines"],
  "path": {"Left": [{"x": 0, "y": 0, "t_ms": 0}, null], "Right": []}
}
```

Symbols use `"bbox"` instead of `"polygon"`, and `"room"` is the name of the room they're in. They also carry `"symbol"` (id, kind, rotation, on_wall). A symbol on a wall has `"type": "entrance"`: its `"bbox"` is the entrance zone, `"room"` and `"entrance_to"` name the room it leads into, and `"symbol_bbox"` is the mark itself. In `path`, `null` marks a gap: the hand wasn't seen, it was too far off the map, or it jumped further than a hand can move in one frame.

---

## 7. Key algorithms

### 7.1 Scoring rubric (`paper_locator.alignment_score`)

The frame's traced ink is warped into PNG space through the candidate crop and classified (dots, symbols, walls) using PNG-scale sizes. Each class is then compared only with the PNG's ink of the same class:

- **Precision:** the share of traced pixels within 5 px of a printed pixel of the same class.
- **Recall:** the share of printed pixels within 5 px of a traced pixel.
- **F:** F-beta with β = 0.5, so precision counts twice as much. Hands hide ink, which costs recall, not precision.
- **Score** = 0.4·F(walls) + 0.4·F(symbols) + 0.2·F(dots), renormalized if a class is absent from the map.

Three refinements make the score fair across maps and participants:

- **Textures are ignored.** Hatched and dotted areas (`ReferenceMap.texture`) blur into gray through the camera. Before this, on a map with a hatched corridor (P54), the hatch lines made up two thirds of the "walls", so a perfect crop scored 0.58 and never locked (S-6_Elevator was never found). Now it scores 0.74–0.85.
- **Symbols and dots stand in for each other.** Blur runs a dashed line's dashes together into symbol-sized marks, which then flip between the two classes from frame to frame.
- **Covered parts aren't expected** (`visible`, from `paper_model`). Recall only counts printed pixels that aren't under a hand, sleeve or object. A class with < 15% of its pixels in view is skipped; if the whole map is that hidden, visibility is ignored.

Measured on S-19:

| Candidate | Score |
|---|---|
| Right orientation | 0.98–0.99 |
| Same map rotated 180° | ~0.40 |
| Rotated 90° or 270° | 0.10–0.14 |
| Decoy sheet | 0.03–0.04 |
| Blank page | < 0.07 |

Symbols decide the orientation, because walls are near-symmetric.

### 7.2 Traced-line refinement (`corner_fitting.refine_with_traced_lines`)

ICP over a homography:

1. Take traced frame pixels inside the crop + 10%, minus marks < 9 px (dots), up to 2,500 of them.
2. Push them into PNG space.
3. Pair each with the nearest printed **wall or symbol** pixel within the round's radius (14, 10, 7, 5, 4 px).
4. Re-fit with RANSAC (3 px).

Dots are excluded on both sides, because their regular spacing let a shifted crop still fit.

### 7.3 Outline check (`crop_checker.outline_agreement`)

On this map's evenly sized rooms, a crop shifted (or shrunk) by one room still lines most walls up with other walls, and can score 0.5–0.6. The outline check catches this from the image alone: 40 samples per edge, each comparing 8 px inside with 8 px outside, where the inside must be ≥ 25 gray levels brighter.

| Crop | Outline agreement |
|---|---|
| Correct (hands on the page) | 0.81–0.82 |
| Stuck one room off | 0.47–0.57 |

The threshold is 0.65.

### 7.4 Shift search (`corner_fitting.shift_candidates`)

Warp the traced walls and symbols into PNG space through the current crop, then cross-correlate them with the PNG's walls and symbols over shifts up to ±35%, using one FFT. Each of the 5 strongest peaks is a restart point for ICP, and the best result that passes both checks wins. This runs every 3 frames while nothing passes; it is what recovers a crop that slipped.

### 7.5 Room detection (`room_tracking.detect_rooms`)

1. Dilate the walls by the sealing width, so doorways close.
2. Enclosed white components that don't touch the image border and are ≥ 0.2% of the map become seeds.
3. A nearest-seed distance transform assigns every non-wall pixel inside the map outline to a room.
4. Each room is saved as an outline polygon.

On map E this finds 11 rooms (10 rooms + the corridor). The sealing width it picks automatically is 33 px.

---

## 8. Settings worth knowing

| Setting | File | Value | Effect |
|---|---|---|---|
| `LOCK_SCORE` | auto_crop | 0.60 | Score needed for first lock / recovery |
| `TRACK_SCORE` | auto_crop | 0.40 | Per-frame acceptance |
| `STRONG_SCORE` | auto_crop | 0.60 | Above this, skip paper-edge candidates (~75 ms saved) |
| `SEARCH_EVERY` | auto_crop | 10 | Frames between searches before first lock |
| `COLD_START_STRETCHES` | auto_crop | 0.85, 1, 1.15 | Hidden-side distances tried before the first lock |
| `TEXTURE_DENSITY` / `_WINDOW` | paper_locator | 11% / 41 px | What counts as a hatched / dotted area of the PNG |
| `MIN_VISIBLE` | paper_locator | 15% | Share of a class that must be uncovered to judge it |
| `CHROMA_SIGMAS` / `CHROMA_FLOOR` | paper_model | 3.5 / 1.5 | How close to the paper's color a pixel must be |
| `OCCLUDER_MARGIN` | paper_model | 8 px | Ink this close to an occluder is its outline, not print |
| `QUALITY_MIN_TRACKED` / `_MAX_GAP_S` | data_export | 70% / 10 s | When a run is flagged "check by hand" |
| `CORNER_SAMPLES_PER_SECOND` | data_export | 4 | Corner-motion samples per second |
| `PAGE_INCHES` | units | 8.5 × 11 | Physical sheet size for pixel → inch conversion |
| `SEARCH_MARGIN` | paper_locator | 0.35 | Crop growth for the search window and tracing region (20% tested: 3× worse) |
| `SCORE_TOLERANCE` | paper_locator | 5 px | Rubric match distance |
| `PAPER_SAT_MAX` | paper_locator | 55 | Skin rejection ceiling |
| `OUTLINE_MIN` | crop_checker | 0.65 | Outline check threshold |
| `MAX_JUMP` | crop_checker | 8% diag | Max corner move per trusted frame |
| `ICP_TOLERANCES` | corner_fitting | 14…4 px | ICP pairing radii |
| `SMOOTHING` | corner_fitting | 0.65 | Share of the new crop |
| `BLACKHAT_KERNEL` / `INK_THRESHOLD` | edge_tracing | 9 px / 30 | What counts as ink |
| `MIN_VISIT_MS` / `EXIT_GRACE_MS` | timing | 1000 / 400 ms | Visit rules |
| `PATH_BREAK_JUMP` | finger_tracking | 140 px | Trail breaks |

---

## 9. Measured results (S-19_Elevator.mp4, map E)

| Measure | Result |
|---|---|
| Map found | 21.0 s (score 0.92). The sheet is face-down until then, and the blank side is correctly rejected. |
| Crop confirmed while the map is on the table (21–106 s) | All but 15 frames (0.5 s); 99.4%. Visually checked frame-by-frame through two-handed slides. |
| After 106 s | Sheets removed from the table, so the crop is correctly "lost" |
| Paper motion between frames | Median 0%, 99th percentile 1.1%, 99.9th percentile 2.7% of the paper's diagonal |
| Crop cost | ~80–100 ms per frame typically (realignment ~0.5 s when it runs) |
| Whole video, batch | ~10 minutes for 1:53 of video, including MediaPipe |
| Rooms | 11 found automatically; 10 visited, 1 only brushed (one earlier run) |

### Across sessions (`benchmark.py`: 10 random videos, 80 labeled frames)

Before and after the paper model, texture-aware scoring and hidden-side completion (runs `baseline` and `v5`, 10 videos in parallel on one machine):

| Measure | Before | After |
|---|---|---|
| Share of all frames with a confirmed crop | 56.6% | 77.4% |
| Labeled frames found (corner error ≤ 25 px, or ≤ 40 px on rough labels) | 47 / 75 | 66 / 75 |
| Missed (map in view, no crop) | 28 | 8 |
| Wrong crop (> 25 px off) | 0 | 1 (a crop held while the paper slid under both arms) |
| Crop on an absent map | 0 / 5 | 0 / 5 |
| Longest unconfirmed stretch | 22.5 s | 12.9 s |
| S-6_Elevator (hatched corridor) | never found | 64.7% of frames |
| S-9_Inaccessible (head over the map) | 4.7% | 41.2% |
| Time per frame (crop only) | 157 ms | 267 ms |

The extra time is spent on the heavily covered videos, where the tracker now keeps trying (backups, and a whole-frame search every 10 held frames) instead of dropping the map; an easily tracked video runs as fast as before. Most "checked" labels were taken from verified crops of these runs, so small corner errors slightly favor the runs they came from; the miss and wrong-crop counts don't depend on that.

---

## 10. Known limitations

- **Skin can pass as paper.** For this participant, pale skin passes the paper filter, so blob outlines grow up the arm. The crop then relies on printed lines (ICP, outline check) when hands cover the page.
- **Tuned on one video and one map.** A map without symbols, very different line weights, or a different camera setup may need the score thresholds adjusted. Check each batch run's `finger_paths.png`.
- **Video → map pairs include assumptions.** `loop_pipeline.PAIRS` guesses which file was shown for P29 (`P29` vs `doors_P29`), A9 (`A9` vs `corridor_A9`) and A11 (`A11` vs `A11_staggered`). Confirm with the Results sheet before relying on those runs.
- **Interrupted runs aren't saved.** Only `q` saves early; Ctrl+C or a crash leaves just `map.json`.
- **Symbol first-touch time isn't in the CSVs.** Only room visits are listed in order. Time to first touch a symbol has to be computed from `finger_positions.json` and the symbol's `bbox` / `entrance_zone` in `map.json`.
- **Speed.** Processing runs at ~6 fps; the first 21 s of S-19 stutter in display mode because of whole-frame searches every 10 frames.
- **Display mode** was checked with a screenshot harness, not driven on a real screen.
- **Auto-generated names.** Rooms are named `Room N` in reading order; rename them in `map.json`.
- **Symbol names follow the legend in `legends/`.** A symbol is named after the legend entry it matches ("<referent> #<ID>"), wherever it's drawn: the circle-with-dot and the B on map E's walls match Toilet #1 and Toilet #4, though on a wall their timers are entrance timers. The templates come from the symbol pages in `legends/symbols/`, printed like the maps. Very similar entries (#13 circle vs #18, #21 triangle vs #23) are still told apart by small margins; maps E and Stair have been checked. A symbol that matches nothing within 1.5 px comes out as "Unknown symbol". Area patterns are matched by texture, not shape. Wall symbols and doorways are only found on horizontal or vertical walls.

---

## 11. History: from the old code to the new modules

The pre-refactor files (formerly in `old_code/`, no longer in the repo; see git history) map onto today's modules like this:

| Old | New |
|---|---|
| `finger_tracking_manual_objects.py`: `PaperEdgeDetector`, `PagePose`, UI | `paper_locator`, `corner_fitting`, `crop_checker`, `auto_crop`, `manual_crop`, `run_pipeline` |
| `data_collection.py`: fingers, box timers, dashboard data | `finger_tracking`, `timing`, `dashboard` |
| `trace_map.py`: threshold ink, Hough walls, symbol blobs | `edge_tracing` (black-hat ink, classes, merged segments, line graph, region restriction) |

**Behavior changes in the refactor**

- **Orientation:** chosen by the line-scoring rubric instead of SIFT text-weighted matching, which a blank page could fool. There is no fixed 180° rotation.
- **Step 5 (startup manual alignment):** became the Space-key tool.
- **Step 11 (stale side lines):** removed.
- **New:** traced-line refinement, outline check, shift search, and automatic rooms and symbols.
- **Restored from the old code:** page-restricted edge tracing and its `w` overlay labels; the ink-border fallback; the SIFT backup's area-ratio check; SIFT diagnostics in the status bar; the 85% recovery tie-break; transparent-PNG loading; labels on every box; the per-box console summary; the per-symbol CLI listing.

**Since the refactor**

- Symbols are named from the `legends/` legend (`"Elevator #11"`) instead of by rough shape.
- The HTML dashboard was replaced as the main output by plain data files (`data_export.py`). The single `data.csv` was then split into `summary.csv`, `room_order.csv` and `corner_motion.csv`, with times in plain seconds and one column per corner axis, so each opens directly in Sheets.
- Inputs moved to `png_reference_maps/` and `mp4_user_data/`; `loop_pipeline.py` runs the whole study.
- `google_sheets/import_run.gs` imports run folders into a Sheet, one tab per run with three tables.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError ... map.json` / `index.lock` at startup | Windows Controlled Folder Access is blocking `python.exe` or `git.exe` (§2) |
| "Looking for the map…" for a long time | The map isn't face-up, or is mostly covered. Press Space to place the corners by hand. |
| Crop outline on the wrong sheet or in the wrong place | Press Space, drag the corners, then Space again. Check that the cyan lines sit on the printed lines. |
| Rooms look wrong | Press `f` during a run to see the room outlines on the video, or check `rooms` in the run's `map.json` (and `python units.py <map>.png` for their sizes). Doorway sealing is automatic; `detect_rooms(walls, gap=…)` can override it. |
| A symbol has the wrong name | `python symbol_identification.py <map>.png` lists every symbol's legend match and distance and saves `<map>.symbols.png`. Matches near 1.5 px are borderline. |
| Only one hand detected | Lighting or motion blur; the crop is upscaled up to 2.5× already |
| `File not found: ...` at start | Pass paths including the folder: `mp4_user_data/<video>.mp4`, `png_reference_maps/<map>.png` |
| Run folder has only `map.json` | The run is still going, or it crashed / was stopped with Ctrl+C. Only `q` saves early. |
| Sheets: Import does nothing / shows nothing | An old copy of `import_run.gs`. Paste the current file again, save, refresh the sheet. |
| Sheets: `PERMISSION_DENIED ... reading from storage` | More than one Google account signed in. Use an Incognito window with only the sheet owner's account. |
| Sheets: "Tables were not created ... because ..." | The reason is in the message. Usually the Google Sheets API service isn't added: Apps Script editor → Services → + → Google Sheets API → Add → save. |
