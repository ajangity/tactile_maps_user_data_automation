# Tactile Map Interaction Analysis

**A computer vision pipeline that turns tactile map user-study videos into per-room and per-symbol touch data, replacing frame-by-frame manual coding.**

Built in Prof. Roberto Manduchi's Computer Vision Lab at UC Santa Cruz. Python, OpenCV, NumPy, MediaPipe.

<p align="center">
  <img src="documentation/media/tracking-demo.gif" alt="A printed map slides under a hand while a tracked outline follows it and the fingertip path is drawn in map coordinates" width="720">
  <br><sub>Re-created illustration (no participant footage): the tracked crop follows the sheet, and the fingertip is projected into map coordinates on the right.</sub>
</p>

## Why it exists

Tactile maps are raised-line floor plans that blind and low-vision people read by touch. Designing good tactile symbols takes user studies: a participant explores a printed map while a camera records from above, and researchers need to know which rooms and symbols they touched, for how long, in what order, and with which hand. Coding that by hand means scrubbing every video with a stopwatch. This study had 20 participants, 178 videos, and about 4.5 hours of footage.

Given a session video and the floor plan PNG that was printed for it, this pipeline finds the map in every frame, tracks each index fingertip, projects it into the map's own pixel coordinates, and times every visit to each room and symbol, with no per-map or per-participant tuning.

## Results

| | |
|---|---|
| Videos processed | **178** (4.5 hrs, 487K frames), end to end |
| Benchmark accuracy | **72 of 75** map-visible frames correct, up from 47 (median corner error ~3 px) |
| Frames tracked | **87%**, up from 57% |
| Automatic quality checks | **89.9%** of runs pass; the rest are flagged for review |
| Map understanding | **328** rooms and **527** symbols across 30 floor plans, 93.4% matched to the legend |

<details>
<summary>Benchmark history</summary>

Every tracker change is gated on a fixed benchmark of 80 labeled frames from 10 random videos (75 with the map in view, 5 without it to catch false detections).

| Version | Correct | Missed | Frames tracked | Worst gap |
|---|---|---|---|---|
| Baseline | 47 / 75 | 28 | 56.6% | 22.5 s |
| v5: paper model, texture-aware scoring | 66 / 75 | 8 | 77.4% | 12.9 s |
| v6: outline-check bypass, re-search | 72 / 75 | 2 | 87.0% | 12.8 s |
| v7: map partly off-frame (current) | 72 / 75 | 2 | 86.8% | 12.8 s |

</details>

## How it works

<p align="center"><img src="documentation/media/pipeline.svg" alt="Pipeline: understand map, track the sheet, track fingers, time visits, export" width="820"></p>

1. **Understand the map (once per video).** A morphological black-hat filter pulls ink off the page. Walls become a graph of segments (Hough). Rooms are found by sealing doorway gaps and growing regions back to the walls with a distance transform. Symbols are thinned (Zhang-Suen) and matched to templates cut automatically from the legend pages with rotation-aware chamfer distance.
2. **Score any candidate pose.** Ink traced from the frame is warped into the map through the candidate homography and compared class by class (walls, symbols, dots) with a precision-weighted F0.5 score. A hand hides ink, which costs recall but not precision, so occlusion is forgiven and misalignment is not. The correct pose scores 0.98, a 180° flip about 0.40, and a decoy sheet 0.04.
3. **Track the sheet every frame.** A per-video paper-color model in LAB space masks out hands and sleeves. The main tracker refines last frame's homography with ICP against the printed lines and re-fits it with RANSAC (83.8% of frames). Fallbacks, in order: paper-edge fit, FFT shift search, SIFT/ORB features with MAGSAC, and Lucas-Kanade optical flow.
4. **Track fingers and time visits.** MediaPipe runs on an upscaled crop around the paper, and each index fingertip goes through that frame's homography into map pixels. A visit ends after 0.4 s without contact and counts only if it lasts at least 1 s. Every timer also runs per hand.
5. **Export.** Plain CSV and JSON per run, an HTML dashboard, and a Google Apps Script add-on that imports runs into Sheets.

The full write-up, including limitations, is in [`documentation/PROJECT_WRITEUP.md`](documentation/PROJECT_WRITEUP.md). A file-by-file guide is in [`documentation/CODEBASE.md`](documentation/CODEBASE.md).

## Running it

Requirements: Python with `opencv-python` (or `opencv-contrib-python`), `mediapipe`, and `numpy`, plus `hand_landmarker.task` in the project folder.

```bash
pip install opencv-contrib-python mediapipe numpy

# one video + its map (with a live window; press i for controls)
python run_pipeline.py mp4_user_data/S-19_Elevator.mp4 png_reference_maps/distractor_floorplan_E.png

# same, headless
python run_pipeline.py mp4_user_data/S-19_Elevator.mp4 png_reference_maps/distractor_floorplan_E.png --no-display

# every video/map pair, each in its own process, then flag runs that need review
python loop_pipeline.py

# regression benchmark
python benchmark.py run --tag NAME
```

Study videos are not included in this repository. See [`mp4_user_data/README.md`](mp4_user_data/README.md) for the naming scheme.

## Repository layout

| File | Role |
|---|---|
| `run_pipeline.py` | Entry point: one video and one map |
| `loop_pipeline.py`, `flag_runs.py` | Batch runner (one subprocess per session) and automatic quality checks |
| `edge_tracing.py`, `room_tracking.py`, `symbol_identification.py` | Map understanding: walls, rooms, symbols |
| `paper_locator.py`, `corner_fitting.py`, `crop_checker.py`, `paper_model.py`, `auto_crop.py` | Finding and tracking the map in every frame |
| `finger_tracking.py`, `timing.py` | Fingertips in map coordinates, visit timers |
| `data_export.py`, `dashboard.py`, `google_sheets/` | CSV/JSON export, HTML dashboard, Sheets importer |
| `place_corners.py`, `manual_crop.py` | Human-in-the-loop corner editor for flagged runs |
| `benchmark.py` | Labeled-frame regression benchmark |

## Author

**Arya Jangity**, Robotics Engineering, UC Santa Cruz · [Portfolio](https://ajangity.github.io/) · [Project page](https://ajangity.github.io/work/tactile-maps.html)
