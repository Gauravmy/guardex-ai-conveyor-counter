# Technical report — real-time conveyor belt counter

The task is solved with classical computer vision on the CPU (Python, OpenCV, NumPy, PyYAML).
No neural network and no pretrained model is used .

All numbers below were produced by the evaluation scripts in this repository on this machine (Intel laptop
CPU (12th-gen / Alder Lake), Windows 11, Python 3.11, OpenCV 4.12).


### Problem analysis

* The background (the belt) moves, and objects stop when the belt stops. Motion-based foreground detection
  (MOG2, frame differencing) therefore fails in exactly the hard cases.
  **Decision:** detect objects by *appearance* (not belt material) and measure the belt by *motion* (optical
  flow on belt pixels only). The two measurements use disjoint pixels, so belt speed and object speed are
  independent, and a slipping object shows a different speed from the belt.
* Off-angle camera: speeds in pixels depend on the position in the image. **Decision:** a 4-point homography
  to a top-down metric view (0.5 px/mm). Without calibration the system still runs and reports px/s.
* Real time on modest hardware: every stage is O(pixels) on a 600×250 rectified view, with sparse optical
  flow (~150 points) instead of dense flow.

### Pipeline

| stage | method |
|---|---|
| rectify | homography → 600×250 top-down view (400 mm belt + 50 mm static rail on each side) |
| illumination | 2-D lighting field from 20 mm block means of belt pixels (previous object mask excluded), two-scale fill, divided out → handles dimming, flicker, moving shadow bands, vignetting |
| detection | Lab distance to the median belt colour (darker-than-belt down-weighted against shadows, chroma up-weighted), adaptive MAD threshold, open/close/fill, connected components |
| touching objects | recursive convexity-defect cut between two concave pinch points (depth ≥ max(8 mm, 0.12·r)); marker watershed available as an option |
| belt speed | grid points on belt texture outside objects, pyramidal Lucas-Kanade, forward-backward check, MAD outlier rejection, median; camera shake removed with the static rails (row-linear model); EMA; RUNNING/STOPPED from a 0.3 s mean with hysteresis (6 / 12 mm/s) and short holds |
| tracking | centroid tracker; prediction = measured belt displacement + per-track learned slip; gated greedy assignment; confirmation after 3 hits; coasting (frozen while the belt is stopped); new tracks suppressed inside an existing footprint |
| counting | a track is counted once when its along-belt coordinate crosses the line while it is detected; tracks born after the line never count |
| object speed | least-squares slope of position vs timestamp over 0.4 s + EMA, camera-shake corrected; partly visible objects use their visible edge |

### Evaluation method

* 8 scenarios (`normal`, `variable_speed`, `stop_restart`, `close_spacing`, `touching_overlap`, `colors_sizes`,
  `lighting`, `full_demo`), plus `full_demo` without calibration (px/s), plus 2 held-out random seeds per
  scenario (16 videos that were not used for tuning).
* Counting is scored per event: each predicted count is matched one-to-one to a ground-truth crossing
  (±0.6 s, ±80 mm). This gives TP / FP / FN and duplicate counts. **Boundary rule:** crossings in the last
  0.6 s of a video are ignored for *both* ground truth and prediction, because a crossing completed after
  the last frame cannot be matched. Raw results without this rule are always reported as well.
* Speeds are compared per frame with ground truth (MAE, median AE, steady vs changing speed, belt stopped
  ≥ 0.5 s). The stop/restart latency of the status is also measured.

### Results (synthetic videos)

All numbers are produced by `python src/run_scenarios.py --regenerate --seeds 2`, the final run of 10 December 2026.
The full report is `results/scenario_report.md`, the machine-readable results are
`results/scenario_results.csv` / `.json`, and every run also writes `metrics.json`. The console log is
`results/run_scenarios_console_log.txt`. Everything is measured against the generator's per-frame
ground truth; no number is typed in by hand. **All videos are synthetic.**

**Evaluation rules.**
- Counting is evaluated per *event* (an object crossing the line). Each event is matched one-to-one
  within ±0.6 s and ±80 mm laterally, so a miss and a false count cannot cancel out.
- *Boundary rule (adjusted):* events in the last 0.6 s of a video are ignored for **both** ground
  truth and prediction, because a crossing that completes after the last frame cannot be matched.
- **Raw** numbers without this rule are reported as well. In this run, raw and adjusted contain the
  same errors; the boundary rule only removes correctly counted end-of-video events from both sides.

#### Counting: 8 scenarios + uncalibrated px/s run

| scenario | GT (adj.) | pred. | FP | FN | dup. | precision | recall | F1 adjusted | GT / pred / FN (raw) | F1 raw | touching/overlap recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | 12 | 12 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 12 / 12 / 0 | 1.000 | – |
| variable_speed | 16 | 16 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 17 / 17 / 0 | 1.000 | – |
| stop_restart | 10 | 10 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 11 / 11 / 0 | 1.000 | – |
| close_spacing | 27 | 27 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 28 / 28 / 0 | 1.000 | – |
| touching_overlap | 22 | 22 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 24 / 24 / 0 | 1.000 | 14/14 |
| colors_sizes | 15 | 14 | 0 | 1 | 0 | 1.000 | 0.933 | 0.966 | 16 / 15 / 1 | 0.968 | – |
| lighting | 17 | 17 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 17 / 17 / 0 | 1.000 | 4/4 |
| full_demo | 31 | 30 | 0 | 1 | 0 | 1.000 | 0.968 | 0.984 | 32 / 31 / 1 | 0.984 | 13/14 |
| full_demo, **no calibration (px/s)** | 31 | 29 | 0 | 2 | 0 | 1.000 | 0.935 | 0.967 | 32 / 30 / 2 | 0.968 | 13/14 |

**Failures (documented, not hidden):**
- `colors_sizes` misses one low-contrast object.
- `full_demo` misses a small **dark-grey** object that is partly covered by another (only its bright
  rim is segmented).
- The px/s run (no homography) additionally misses one object at t = 15.0 s.
- There were no false counts in these 9 runs.

**Held-out check:** 2 new random seeds per scenario, never used for tuning, 16 videos.

| | GT | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| all 16 held-out videos | 303 | 301 | 2 | 2 | 0.993 | 0.993 | 0.993 |

All held-out errors are in `colors_sizes` and `full_demo`:
- Both misses are **dark-grey bottles** (`colors_sizes` seed 1033, `full_demo` seed 1042).
- Both false counts are **duplicates** of a real object (`full_demo` seeds 1042 and 1059), caused by
  a fragmented object being counted twice.
- The other 6 scenarios × 2 seeds are error-free. Per-seed results are in `results/scenario_report.md`.

#### Speed (mm/s, calibrated)

| scenario | belt MAE | belt MAPE % | belt, stopped ≥0.5 s | RUN/STOP accuracy | object MAE | object median AE | object MAE steady | object MAE speed changing | object, stopped ≥0.5 s | objects within ±10 % |
|---|---|---|---|---|---|---|---|---|---|---|
| normal | 1.11 | 0.74 | – | 1.000 | 1.43 | 0.84 | 1.43 | – | – | 99.7 % |
| variable_speed | 1.92 | 1.32 | – | 1.000 | 3.99 | 2.52 | 1.34 | 7.23 | – | 97.6 % |
| stop_restart | 2.58 | 2.77 | 1.09 | 0.953 | 5.19 | 1.15 | 1.66 | 18.75 | 0.87 | 78.9 % |
| close_spacing | 1.11 | 0.65 | – | 1.000 | 1.29 | 0.78 | 1.29 | – | – | 99.8 % |
| touching_overlap | 1.05 | 0.70 | – | 1.000 | 2.77 | 1.11 | 2.77 | – | – | 96.8 % |
| colors_sizes | 1.03 | 0.68 | – | 1.000 | 1.48 | 0.83 | 1.48 | – | – | 99.8 % |
| lighting | 1.64 | 1.09 | – | 1.000 | 2.19 | 1.16 | 2.19 | – | – | 98.7 % |
| full_demo | 2.43 | 2.01 | 2.38 | 0.985 | 4.61 | 2.23 | 2.39 | 10.10 | 2.13 | 92.0 % |

Held-out seeds: the mean belt MAE is 1.02–2.55 mm/s and the mean object MAE is 1.46–5.96 mm/s per
scenario (`results/scenario_report.md`).

* **Stopped belt:** once the belt has been stopped for 0.5 s, belt speed reads 1.09 / 2.38 mm/s MAE
  and object speed 0.87 / 2.13 mm/s, i.e. ≈ 0. (`full_demo` stops while the lights are dimmed, so
  flow is noisier.)
* **Status latency:** STOPPED is reported 0.32–0.40 s after the real stop, and RUNNING 0.32–0.36 s
  after the restart, with exactly one transition per real event. In px/s mode (no calibration) the
  latencies are 0.08 s and 0.64 s.
* **Speed changes:** the larger "changing" errors, and the 79 % within ±10 % in `stop_restart`, come
  from the lag of the 0.4 s line fit during hard braking and acceleration.

#### Processing speed (measured, CPU only)

The machine is a **12th-gen Intel Core i3-1215U** laptop (6 cores / 8 threads, on AC power; Windows
reported 1.2 GHz during the runs), with Python 3.11 and OpenCV 4.12, running as a single process.

| measurement | processing (rectify + detect + belt flow + tracking) | full loop (+ decode, dashboard, video + CSV writing) |
|---|---|---|
| final suite, 9 runs (machine also busy with other jobs) | 43–67 ms → **14.9–23.0 FPS** | 8.3–12.5 FPS |
| re-run on an idle machine: `normal` / `full_demo` | 42.6 / 44.0 ms → **23.5 / 22.7 FPS** | 13.5 / 13.0 FPS |
| reproducibility re-run from the restructured repository, later the same day: `normal` / `full_demo` | 14.0 / 29.8 ms → **71.3 / 33.6 FPS** (full_demo p95 38.8 ms → 25.8 FPS) | 37.9 / 18.8 FPS |

The re-run produced exactly the same counts and speed errors as the suite (`results/fps_recheck/`). On
`full_demo` its stages took: detection 18.1 ms, belt flow 8.9 ms, rectification 1.4 ms, tracking 1.4 ms.

**Honest assessment.**
- The same code on the same video ran at **22.7–33.6 FPS** (processing, `full_demo`) on this i3 laptop,
  depending on the machine's state at the time (power/thermal management; Windows reported 1.2 GHz in
  both sessions, so the cause is not proven).
- So processing keeps up with the 25 FPS source on average in the faster state, and is just below real
  time in the slower state. The **full loop with dashboard and video writing (13.0–18.8 FPS) is not real
  time** on this laptop.
- Ways to reach real time on such hardware:
  - lower `calibration.px_per_mm` from 0.5 to about 0.35, which shrinks the image the detector works on;
  - set `output.save_video: false`, which removes the video writer;
  - process only every 2nd frame (this needs a small code change).

  None of these options was benchmarked here.

`python tests/test_components.py`: **15/15 component tests pass** (re-run after the final suite).


### Limitations (Task 1)

* Tested on synthetic video only. A real installation needs calibration (`calibrate.py`) and a check of the
  detection threshold and belt colour model.
* Objects with almost the belt's colour and brightness (dark grey on a dark belt) are the main source of
  misses. Partly hidden low-contrast objects can fragment, which can cause a duplicate count.
* Long chains (4+) of touching boxes can be cut in the wrong place. Heavy overlap of two similar objects with
  no concave pinch point cannot be separated in 2-D.
* The belt must have some visible texture for optical flow; a perfectly uniform belt gives no belt speed
  (objects would still be counted).
* The status reacts 0.3–0.4 s after a real stop or start (averaging window + hold). During hard braking the
  object speed lags by the 0.4 s fit window.
* On the test laptop (Core i3-1215U), processing of `full_demo` ran at 22.7–33.6 FPS for a 25 FPS source depending on the machine's state, so it is borderline real time; the full loop with dashboard and video writing (13.0–18.8 FPS) is not real time. Detection is the bottleneck.


