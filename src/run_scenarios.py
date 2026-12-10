"""
Run the full pipeline on every test scenario and write a results report.

    python src/run_scenarios.py                 # all scenarios (generates missing videos)
    python src/run_scenarios.py --seeds 3       # + 3 extra random seeds per scenario (robustness)
    python src/run_scenarios.py --only normal stop_restart

Outputs:
    outputs/<scenario>/...                  annotated video, CSV logs, debug frames, metrics.json
    outputs/scenario_results.json           every metric
    outputs/scenario_report.md              summary table (numbers copied from metrics.json)
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from evaluate import evaluate, print_report
from main import run
from utils import PROJECT_DIR, ensure_dir, load_config
from video_generator import SCENARIOS, generate

SCREENSHOT_TIMES = {"full_demo": [4.0, 12.0, 19.0, 22.5, 27.0, 38.5]}


EVAL_ONLY = False


def run_one(cfg, name, video, gt, out_dir, save_video=True, uncalibrated=False):
    c = json.loads(json.dumps(cfg))           # deep copy
    if EVAL_ONLY and (Path(out_dir) / "summary.json").exists():
        return evaluate(gt, out_dir, c)
    c["output"]["save_video"] = save_video
    if not save_video:
        c["output"]["max_debug_frames"] = 0
    run(c, str(video), None, out_dir, display=False, force_uncalibrated=uncalibrated,
        screenshot_times=SCREENSHOT_TIMES.get(name) if save_video else None, quiet=True)
    return evaluate(gt, out_dir, c)


COLUMNS = ["scenario", "frames", "gt_count", "predicted", "tp", "fp", "fn", "duplicates", "precision", "recall", "f1",
           "raw_gt", "raw_pred", "raw_fp", "raw_fn", "raw_f1", "touching_overlap_recall",
           "belt_mae", "belt_mape_pct", "belt_mae_stopped_settled", "status_accuracy",
           "obj_mae", "obj_median_ae", "obj_mae_steady", "obj_mae_changing", "obj_mae_stopped_settled",
           "obj_within_10pct", "proc_ms", "proc_fps", "loop_fps"]


def flat(name, r) -> dict:
    c, b, o, t = r["counting"], r["belt_speed"], r["object_speed"], r["timing"]
    g = lambda d, k: None if not isinstance(d, dict) else d.get(k)
    grp = c.get("recall_by_group", {})
    to_gt = sum(grp.get(k, {}).get("gt", 0) for k in ("touching", "overlap"))
    to_det = sum(grp.get(k, {}).get("detected", 0) for k in ("touching", "overlap"))
    return dict(scenario=name, frames=r["frames_evaluated"], gt_count=c["gt_count"], predicted=c["predicted_count"],
                tp=c["tp"], fp=c["fp"], fn=c["fn"], duplicates=c["duplicates"], precision=c["precision"],
                recall=c["recall"], f1=c["f1"], raw_gt=c["raw"]["gt_count"], raw_pred=c["raw"]["predicted_count"],
                raw_fp=c["raw"]["fp"], raw_fn=c["raw"]["fn"], raw_f1=c["raw"]["f1"],
                touching_overlap_recall=f"{to_det}/{to_gt}" if to_gt else "-",
                belt_mae=g(b.get("all"), "mae"), belt_mape_pct=b.get("mape_pct_when_running"),
                belt_mae_stopped_settled=g(b.get("stopped_settled"), "mae"), status_accuracy=b.get("status_accuracy"),
                obj_mae=g(o.get("all"), "mae"), obj_median_ae=g(o.get("all"), "median_ae"),
                obj_mae_steady=g(o.get("steady"), "mae"), obj_mae_changing=g(o.get("changing"), "mae"),
                obj_mae_stopped_settled=g(o.get("stopped_settled"), "mae"), obj_within_10pct=o.get("within_10pct"),
                proc_ms=t["proc_ms_mean"], proc_fps=t["proc_fps"], loop_fps=t["loop_fps"])


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("-" if r[c] is None else str(r[c]) for c in cols) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=0, help="extra random seeds per scenario")
    ap.add_argument("--config", default=None)
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--evaluate-only", action="store_true", help="re-evaluate existing outputs without re-running")
    a = ap.parse_args()
    cfg = load_config(a.config)
    global EVAL_ONLY
    EVAL_ONLY = a.evaluate_only
    names = a.only or list(SCENARIOS)
    out_root = ensure_dir(PROJECT_DIR / "outputs")
    results, seed_results = {}, {}
    t0 = time.perf_counter()

    for name in names:
        video = PROJECT_DIR / "samples" / f"{name}.mp4"
        gt = video.with_name(f"{name}_gt.json")
        if a.regenerate or not video.exists() or not gt.exists():
            generate(cfg, name)
        r = run_one(cfg, name, video, gt, out_root / name)
        print_report(r)
        results[name] = r

    # px/s fallback: same video, calibration switched off
    if "full_demo" in names:
        r = run_one(cfg, "full_demo", PROJECT_DIR / "samples/full_demo.mp4", PROJECT_DIR / "samples/full_demo_gt.json",
                    out_root / "full_demo_uncalibrated", save_video=True, uncalibrated=True)
        print_report(r)
        results["full_demo (UNCALIBRATED, px/s)"] = r

    # robustness: other random seeds (different objects, spacing, colours, noise)
    for name in names if a.seeds else []:
        for k in range(a.seeds):
            seed = 1000 + 17 * k + SCENARIOS[name]["seed"]
            vid = PROJECT_DIR / "samples" / "seeds" / f"{name}_s{seed}.mp4"
            gt = vid.with_name(vid.stem + "_gt.json")
            if not vid.exists() or not gt.exists():
                generate(cfg, name, vid, seed)
            r = run_one(cfg, name, vid, gt, out_root / "seeds" / vid.stem, save_video=False)
            seed_results.setdefault(name, []).append(r)
            c = r["counting"]
            print(f"  seed {seed}: GT {c['gt_count']} pred {c['predicted_count']} F1 {c['f1']:.3f} "
                  f"belt MAE {r['belt_speed']['all'].get('mae')} obj MAE {r['object_speed']['all'].get('mae')}")

    with open(out_root / "scenario_results.json", "w", encoding="utf-8") as f:
        json.dump(dict(main=results, seeds=seed_results), f, indent=2)

    lines = ["# Task 1 - scenario results (generated by run_scenarios.py)", "",
             f"Machine: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
             f"Python {platform.python_version()} | OpenCV {cv2.__version__} | CPU only, single process",
             f"Config: {a.config or 'config.yaml'} | total wall time {time.perf_counter() - t0:.0f} s", "",
             "All numbers below are computed by evaluate.py from the logs of an actual run against the generator's "
             "per-frame ground truth. Nothing is excluded except by the boundary rule below, and raw numbers are shown too.",
             "", "**Boundary rule (adjusted columns):** count events in the last 0.6 s of a video are ignored for BOTH "
             "ground truth and prediction, because an object whose centre crosses the line after the last frame cannot be "
             "matched (and a count right at the end may belong to a crossing that completes after the video). "
             "`raw_*` columns use every event.", "",
             "Speeds in mm/s. `*_stopped_settled` = frames where the real belt has been stopped for >= 0.5 s "
             "(expected ~0). 'proc' = rectify + detection + belt flow + tracking (sustained average over the whole video); "
             "'loop FPS' also includes video decoding, dashboard drawing and writing the annotated video + CSV logs.", "",
             "## Counting", ""]
    flats = [flat(k, r) for k, r in results.items()]
    lines += md_table(flats, ["scenario", "frames", "gt_count", "predicted", "tp", "fp", "fn", "duplicates", "precision",
                              "recall", "f1", "touching_overlap_recall"])
    lines += ["", "### Raw (no boundary rule)", ""]
    lines += md_table(flats, ["scenario", "raw_gt", "raw_pred", "raw_fp", "raw_fn", "raw_f1"])
    lines += ["", "## Speed", ""]
    lines += md_table(flats, ["scenario", "belt_mae", "belt_mape_pct", "belt_mae_stopped_settled", "status_accuracy",
                              "obj_mae", "obj_median_ae", "obj_mae_steady", "obj_mae_changing",
                              "obj_mae_stopped_settled", "obj_within_10pct"])
    lines += ["", "## Timing (measured)", ""]
    lines += md_table(flats, ["scenario", "proc_ms", "proc_fps", "loop_fps"])
    import csv as _csv
    with open(out_root / "scenario_results.csv", "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(flats)
    if seed_results:
        lines += ["", f"## Robustness over {a.seeds} extra random seeds per scenario", "",
                  "| scenario | runs | GT total | TP total | FP total | FN total | precision | recall | F1 | belt MAE (mean) | obj. MAE (mean) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, rs in seed_results.items():
            tp = sum(r["counting"]["tp"] for r in rs)
            fp = sum(r["counting"]["fp"] for r in rs)
            fn = sum(r["counting"]["fn"] for r in rs)
            gtc = sum(r["counting"]["gt_count"] for r in rs)
            p = tp / (tp + fp) if tp + fp else 0
            rc = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * p * rc / (p + rc) if p + rc else 0
            bm = np.mean([r["belt_speed"]["all"]["mae"] for r in rs])
            om = np.mean([r["object_speed"]["all"]["mae"] for r in rs if r["object_speed"]["all"].get("n")])
            lines.append(f"| {name} | {len(rs)} | {gtc} | {tp} | {fp} | {fn} | {p:.3f} | {rc:.3f} | {f1:.3f} | {bm:.2f} | {om:.2f} |")
    lines += ["", "## Counting errors (event level, raw - every event)", ""]
    for name, r in results.items():
        c = r["counting"]["raw"]
        if c["missed"] or c["false"]:
            lines.append(f"- **{name}** (raw): missed {c['missed']}; false {c['false']}")
    lines += ["", "## Belt status transitions (latency = detected - ground truth)", ""]
    for name, r in results.items():
        tr = r["belt_speed"].get("status_transitions")
        if tr:
            lines.append(f"- **{name}**: {tr}")
    (out_root / "scenario_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {out_root / 'scenario_report.md'}")


if __name__ == "__main__":
    main()
