"""
Real-time conveyor belt counter - entry point.

Examples
--------
    python src/main.py --video samples/full_demo.mp4                  # window + outputs
    python src/main.py --webcam 0                                     # live camera (press q to quit)
    python src/main.py --video samples/full_demo.mp4 --no-display --gt samples/full_demo_gt.json
    python src/main.py --video samples/full_demo.mp4 --no-calibration # px/s fallback

Keys in the window:  q / Esc = quit,  p / space = pause.

Per frame:
    read -> rectify (calibration) -> detect objects -> belt optical flow
         -> track + count -> per-object speed -> dashboard -> write outputs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from belt_speed import BeltSpeedEstimator
from calibration import Geometry
from dashboard import Dashboard
from detector import ObjectDetector
from tracker import CentroidTracker
from utils import PROJECT_DIR, ensure_dir, load_config


def open_source(video: str | None, webcam: int | None) -> tuple[cv2.VideoCapture, bool]:
    if video is not None:
        p = Path(video)
        if not p.exists() and (PROJECT_DIR / p).exists():
            p = PROJECT_DIR / p
        if not p.exists():
            raise FileNotFoundError(f"Video file not found: {video}")
        cap = cv2.VideoCapture(str(p))
        is_live = False
    else:
        cap = cv2.VideoCapture(int(webcam))
        is_live = True
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {'webcam ' + str(webcam) if is_live else video}")
    return cap, is_live


def run(cfg: dict, video: str | None = None, webcam: int | None = None, out_dir: str | Path | None = None,
        display: bool = True, max_frames: int | None = None, force_uncalibrated: bool = False,
        screenshot_times: list[float] | None = None, quiet: bool = False) -> dict:
    """Run the full pipeline on one source. Returns a summary dict (also saved to summary.json)."""
    cap, is_live = open_source(video, webcam)
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    if not fps_src or fps_src != fps_src or fps_src <= 1 or fps_src > 240:
        fps_src = float(cfg.get("video", {}).get("fps_fallback", 25))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Source returned no frames")
    H0, W0 = frame.shape[:2]

    geom = Geometry(cfg, (W0, H0), force_uncalibrated=force_uncalibrated)
    detector = ObjectDetector(cfg, geom)
    belt = BeltSpeedEstimator(cfg, geom)
    tracker = CentroidTracker(cfg, geom)
    dash = Dashboard(cfg, geom, tracker.line_pts)

    name = Path(video).stem if video else f"webcam{webcam}"
    out_dir = ensure_dir(out_dir or PROJECT_DIR / "outputs" / name)
    dbg_dir = ensure_dir(out_dir / "debug")
    shot_dir = ensure_dir(out_dir / "screenshots") if screenshot_times else None
    shots = sorted(screenshot_times or [])
    oc = cfg.get("output", {}) or {}
    writer = None
    f_frames = open(out_dir / "frames.csv", "w", newline="", encoding="utf-8")
    f_tracks = open(out_dir / "tracks.csv", "w", newline="", encoding="utf-8")
    w_frames, w_tracks = csv.writer(f_frames), csv.writer(f_tracks)
    w_frames.writerow(["frame", "t", "belt_speed", "belt_raw", "status", "belt_points", "low_texture", "count",
                       "n_detections", "n_tracks", "proc_ms", "loop_ms", "threshold", "illum_gain"])
    w_tracks.writerow(["frame", "t", "id", "x_view", "y_view", "x_mm", "y_mm", "speed", "confirmed", "coasting",
                       "partial", "counted"])

    proc_times, loop_times, stage_ms = [], [], []
    fps_ema = None
    debug_saved, next_debug_t = 0, 0.0
    last_status = None
    idx = 0
    t_wall0 = time.perf_counter()
    paused = False
    unit = geom.unit + "/s"
    if not quiet:
        print(f"[main] source={name} {W0}x{H0} @ {fps_src:.1f} fps | mode: {geom.mode} | view {geom.view_w}x{geom.view_h}")

    try:
        while True:
            t_loop = time.perf_counter()
            if idx > 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
            if frame.shape[:2] != (H0, W0):
                frame = cv2.resize(frame, (W0, H0))
            # timestamps: video files -> frame index / fps (exact, independent of processing speed)
            #             webcams     -> wall clock
            t = idx / fps_src if not is_live else time.perf_counter() - t_wall0
            dt = 1.0 / fps_src if not is_live else (t - prev_t if idx > 0 else 0.0)
            prev_t = t

            t_proc = time.perf_counter()
            view = geom.rectify(frame)
            t1 = time.perf_counter()
            dets, fg, norm = detector.detect(view)
            t2 = time.perf_counter()
            gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
            bstate = belt.update(gray, fg, t, dt)
            t3 = time.perf_counter()
            events = tracker.update(dets, bstate.disp_view, bstate.cam_offset, belt.moving, t, idx)
            t4 = time.perf_counter()
            proc_ms = (t4 - t_proc) * 1000
            stage_ms.append(((t1 - t_proc) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t4 - t3) * 1000))

            loop_fps = 1000.0 / max(1e-3, (loop_times[-1] if loop_times else proc_ms))
            fps_ema = loop_fps if fps_ema is None else 0.9 * fps_ema + 0.1 * loop_fps
            vis = dash.draw(frame, tracker.tracks, bstate, tracker.total, fps_ema, t, norm, fg, bool(events))

            if oc.get("save_video", True):
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_src, (vis.shape[1], vis.shape[0]))
                writer.write(vis)

            # debug frames: periodic + on status changes
            status_changed = last_status is not None and bstate.status != last_status
            if debug_saved < int(oc.get("max_debug_frames", 40)) and (
                    t >= next_debug_t or (status_changed and oc.get("debug_on_events", True))):
                tag = f"{idx:05d}_{'status_' + bstate.status if status_changed else 'periodic'}"
                save_debug(dbg_dir / f"{tag}.jpg", vis, view, norm, fg, detector)
                debug_saved += 1
                if t >= next_debug_t:
                    next_debug_t = t + float(oc.get("debug_every_s", 5.0))
            last_status = bstate.status
            while shots and t >= shots[0]:
                cv2.imwrite(str(shot_dir / f"t{shots.pop(0):05.1f}s.jpg"), vis)

            # logs
            w_frames.writerow([idx, f"{t:.4f}", _f(bstate.speed), _f(bstate.raw_speed), bstate.status,
                               bstate.n_points, int(bstate.low_texture), tracker.total, len(dets),
                               sum(tr.confirmed for tr in tracker.tracks), f"{proc_ms:.2f}",
                               f"{loop_times[-1] if loop_times else 0:.2f}", f"{detector.last_threshold:.1f}",
                               f"{detector.normalizer.last_gain:.3f}"])
            for tr in tracker.tracks:
                xm, ym = geom.view_to_world(tr.cx, tr.cy)
                w_tracks.writerow([idx, f"{t:.4f}", tr.tid, f"{tr.cx:.1f}", f"{tr.cy:.1f}", _f(xm), _f(ym),
                                   _f(tr.speed), int(tr.confirmed), int(tr.coasting), int(tr.det.partial),
                                   int(tr.counted)])

            if display:
                cv2.imshow("Conveyor counter (q = quit, p = pause)", vis)
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("p"), ord(" ")):
                    paused = not paused

            proc_times.append(proc_ms)
            loop_times.append((time.perf_counter() - t_loop) * 1000)
            idx += 1
            if max_frames and idx >= max_frames:
                break
            if not quiet and idx % 250 == 0:
                print(f"  frame {idx}: count={tracker.total} belt={_f(bstate.speed)} {unit} "
                      f"status={bstate.status} proc={np.mean(proc_times[-250:]):.1f} ms")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        f_frames.close()
        f_tracks.close()
        if display:
            cv2.destroyAllWindows()

    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "frame", "track_id", "x_view", "y_view", "x_mm", "y_mm"])
        for e in tracker.events:
            xm, ym = geom.view_to_world(e.cx, e.cy)
            w.writerow([f"{e.t:.4f}", e.frame, e.tid, f"{e.cx:.1f}", f"{e.cy:.1f}", _f(xm), _f(ym)])

    pt, lt = np.array(proc_times or [0]), np.array(loop_times or [0])
    summary = dict(
        source=str(video if video else f"webcam:{webcam}"), frames=idx, mode=geom.mode, unit=unit,
        total_count=tracker.total, view_size=[geom.view_w, geom.view_h], frame_size=[W0, H0],
        timing=dict(
            note="proc = rectify+detect+belt flow+tracking; loop = proc + read/decode + drawing + video/CSV writing"
                 + (" + imshow" if display else ""),
            proc_ms_mean=round(float(pt.mean()), 2), proc_ms_p95=round(float(np.percentile(pt, 95)), 2),
            proc_fps=round(1000.0 / max(1e-6, float(pt.mean())), 1),
            loop_ms_mean=round(float(lt.mean()), 2), loop_ms_p95=round(float(np.percentile(lt, 95)), 2),
            loop_fps=round(1000.0 / max(1e-6, float(lt.mean())), 1),
            stage_ms_mean=dict(zip(["rectify", "detect", "belt_flow", "tracking"],
                                   [round(float(v), 2) for v in (np.mean(stage_ms, axis=0) if stage_ms else [0] * 4)]))),
        outputs=dict(dir=str(out_dir), video=str(out_dir / "annotated.mp4") if oc.get("save_video", True) else None))
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not quiet:
        tm = summary["timing"]
        print(f"[main] done: {idx} frames, total count = {tracker.total}, processing {tm['proc_ms_mean']} ms/frame "
              f"({tm['proc_fps']} FPS), full loop {tm['loop_ms_mean']} ms/frame ({tm['loop_fps']} FPS)")
        print(f"[main] outputs in {out_dir}")
    return summary


def _f(v):
    return "" if v is None else f"{v:.2f}"


def save_debug(path: Path, vis, view, norm, fg, detector) -> None:
    """Debug sheet: annotated frame + [raw view | normalised view | distance map | mask]."""
    dist = detector.last_distance
    dist_img = cv2.applyColorMap(cv2.convertScaleAbs(dist, alpha=255.0 / max(1.0, 3 * detector.last_threshold)),
                                 cv2.COLORMAP_INFERNO) if dist is not None else np.zeros_like(view)
    tiles = [view, norm, dist_img, cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)]
    names = ["raw rectified", "illumination-normalised", f"belt distance (thr={detector.last_threshold:.1f})",
             "object mask"]
    tw = vis.shape[1] // 2
    rows = []
    for img, n in zip(tiles, names):
        s = tw / img.shape[1]
        t_img = cv2.resize(img, (tw, int(img.shape[0] * s)))
        cv2.putText(t_img, n, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(t_img)
    grid = np.vstack([np.hstack(rows[:2]), np.hstack(rows[2:])])
    if grid.shape[1] != vis.shape[1]:
        grid = cv2.resize(grid, (vis.shape[1], int(grid.shape[0] * vis.shape[1] / grid.shape[1])))
    cv2.imwrite(str(path), np.vstack([vis, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description="Real-time conveyor belt object counter (classical CV, CPU only).")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="path to a video file")
    src.add_argument("--webcam", type=int, help="webcam index (e.g. 0)")
    ap.add_argument("--config", default=None, help="config YAML (default: configs/config.yaml)")
    ap.add_argument("--output", default=None, help="output folder (default: outputs/<source name>)")
    ap.add_argument("--no-display", action="store_true", help="headless: no window (servers, benchmarks)")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration -> px/s fallback mode")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--gt", default=None, help="ground-truth JSON -> evaluate after the run")
    ap.add_argument("--screenshots", default=None, help="comma-separated times (s) to save annotated frames")
    args = ap.parse_args()

    if args.video is None and args.webcam is None:
        args.video = "samples/full_demo.mp4"
        print("[main] no source given, using samples/full_demo.mp4 (generate it with video_generator.py)")
    try:
        cfg = load_config(args.config)
        shots = [float(s) for s in args.screenshots.split(",")] if args.screenshots else None
        summary = run(cfg, args.video, args.webcam, args.output, display=not args.no_display,
                      max_frames=args.max_frames, force_uncalibrated=args.no_calibration, screenshot_times=shots)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)
    if args.gt:
        from evaluate import evaluate, print_report
        res = evaluate(args.gt, summary["outputs"]["dir"], cfg)
        print_report(res)


if __name__ == "__main__":
    main()
