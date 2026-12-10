"""
Evaluate a pipeline run against the generator's per-frame ground truth.

Metrics
-------
Counting (event level, not just the final number):
    GT events   = frames where a GT object's centre crosses the counting line.
    Pred events = rows of events.csv.
    One-to-one matching: |dt| <= time_tol and (calibrated) |dy| <= y_tol_mm.
    -> TP, FP, FN, precision, recall, F1.  (A correct final count could hide
       one miss + one false count; event matching exposes that.)
Object speed: every confirmed, non-coasting track row with a speed estimate is
    matched to the nearest GT object centre (<= match_mm) in the same frame.
Belt speed: per-frame estimate vs GT belt speed; RUNNING/STOPPED accuracy and
    the latency of stop / restart detection.

Usage:  python src/evaluate.py --gt samples/full_demo_gt.json --run outputs/full_demo
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils import load_config


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v):
    return None if v in ("", None) else float(v)


def _stats(err: np.ndarray) -> dict:
    if err.size == 0:
        return dict(n=0)
    a = np.abs(err)
    return dict(n=int(err.size), mae=round(float(a.mean()), 2), median_ae=round(float(np.median(a)), 2),
                p90_ae=round(float(np.percentile(a, 90)), 2), rmse=round(float(np.sqrt((err ** 2).mean())), 2),
                bias=round(float(err.mean()), 2))


def gt_crossings(gt: dict, x_line: float) -> list[dict]:
    last = {}
    events = []
    for fr in gt["frames"]:
        for o in fr["objects"]:
            prev = last.get(o["id"])
            if prev is not None and prev[1] < x_line <= o["x_mm"]:
                # linear interpolation of the crossing time
                t0, x0 = prev
                a = (x_line - x0) / max(1e-6, o["x_mm"] - x0)
                events.append(dict(id=o["id"], t=t0 + a * (fr["t"] - t0), y_mm=o["y_mm"]))
            last[o["id"]] = (fr["t"], o["x_mm"])
    return events


def match_events(gt_ev, pr_ev, time_tol, y_tol):
    pairs = []
    for i, g in enumerate(gt_ev):
        for j, p in enumerate(pr_ev):
            dt = abs(g["t"] - p["t"])
            dy = abs(g["y_mm"] - p["y_mm"]) if p.get("y_mm") is not None else 0.0
            if dt <= time_tol and dy <= y_tol:
                pairs.append((dt / time_tol + dy / max(y_tol, 1e-6), i, j))
    pairs.sort()
    ug, up, matched = set(), set(), []
    for _, i, j in pairs:
        if i not in ug and j not in up:
            ug.add(i)
            up.add(j)
            matched.append((i, j))
    return matched


def count_metrics(gt_ev, pr_ev, time_tol, y_tol, group) -> dict:
    m = match_events(gt_ev, pr_ev, time_tol, y_tol)
    tp = len(m)
    fp, fn = len(pr_ev) - tp, len(gt_ev) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    mg = {i for i, _ in m}
    mp = {j for _, j in m}
    false = [j for j in range(len(pr_ev)) if j not in mp]
    # duplicate = an unmatched count close (time + lateral position) to an object that WAS counted
    dup = 0
    for j in false:
        p = pr_ev[j]
        for i in mg:
            g = gt_ev[i]
            dy = abs(g["y_mm"] - p["y_mm"]) if p.get("y_mm") is not None else 0.0
            if abs(g["t"] - p["t"]) <= 2 * time_tol and dy <= y_tol:
                dup += 1
                break
    grp = {}
    for i, g in enumerate(gt_ev):
        k = group.get(g["id"], "") or "single"
        a = grp.setdefault(k, [0, 0])
        a[0] += 1
        a[1] += int(i in mg)
    return dict(gt_count=len(gt_ev), predicted_count=len(pr_ev), tp=tp, fp=fp, fn=fn, duplicates=dup,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                recall_by_group={k: dict(gt=v[0], detected=v[1], recall=round(v[1] / v[0], 4)) for k, v in grp.items()},
                missed=[dict(gt_id=gt_ev[i]["id"], t=round(gt_ev[i]["t"], 2), group=group.get(gt_ev[i]["id"], ""))
                        for i in range(len(gt_ev)) if i not in mg],
                false=[dict(track=pr_ev[j]["id"], t=round(pr_ev[j]["t"], 2)) for j in false])


def evaluate(gt_path, run_dir, cfg: dict | None = None, time_tol: float = 0.6, y_tol: float = 80.0,
             match_mm: float = 40.0) -> dict:
    cfg = cfg or load_config()
    gt_path, run_dir = Path(gt_path), Path(run_dir)
    gt = json.load(open(gt_path, encoding="utf-8"))
    meta = gt["meta"]
    summary = json.load(open(run_dir / "summary.json", encoding="utf-8"))
    calibrated = summary["unit"] == "mm/s"
    frames = _read_csv(run_dir / "frames.csv")
    tracks = _read_csv(run_dir / "tracks.csv")
    events = _read_csv(run_dir / "events.csv")
    n = min(len(frames), len(gt["frames"]))
    gt_frames = gt["frames"][:n]
    t_end = gt_frames[-1]["t"] if n else 0.0

    # ---------------------------------------------------------------- counting
    frac = float(cfg["tracking"]["count_line_fraction"])
    x_line = frac * float(meta["belt_length_mm"])
    group = {o["id"]: o["group"] for o in meta["objects"]}
    gt_all = gt_crossings(dict(frames=gt_frames), x_line)
    pr_all = [dict(t=float(e["t"]), y_mm=_num(e["y_mm"]) if calibrated else None, id=e["track_id"]) for e in events]
    ytol = y_tol if calibrated else 1e9
    # RAW: every event. ADJUSTED: boundary guard - events in the last `time_tol` seconds are ignored for
    # BOTH ground truth and prediction (a crossing that completes after the last frame cannot be matched).
    raw = count_metrics(gt_all, pr_all, time_tol, ytol, group)
    guard = t_end - time_tol
    adj = count_metrics([e for e in gt_all if e["t"] <= guard], [e for e in pr_all if e["t"] <= guard],
                        time_tol, ytol, group)
    counting = dict(adj, raw=raw, end_guard_s=time_tol,
                    boundary_rule=f"adjusted = events with t <= {guard:.2f}s (video end {t_end:.2f}s minus "
                                  f"{time_tol}s) for both GT and prediction; raw = all events")

    # ---------------------------------------------------------------- belt speed
    gt_v = np.array([f["belt_speed_mm_s"] for f in gt_frames])
    est = np.array([_num(f["belt_speed"]) if f["belt_speed"] != "" else np.nan for f in frames[:n]], float)
    tt = np.array([f["t"] for f in gt_frames])
    acc = np.gradient(gt_v, tt) if n > 2 else np.zeros(n)
    warm = tt >= 1.0
    # time since the belt (ground truth) stopped; inf while running
    since_stop = np.full(n, np.inf)
    for i in range(n):
        if gt_v[i] < 1.0:
            since_stop[i] = 0.0 if i == 0 or gt_v[i - 1] >= 1.0 else since_stop[i - 1] + (tt[i] - tt[i - 1])
    settled = np.isfinite(since_stop) & (since_stop >= 0.5)
    valid = warm & np.isfinite(est)
    belt = dict(unit=summary["unit"])
    if calibrated:
        err = est - gt_v
        belt.update(all=_stats(err[valid]),
                    steady=_stats(err[valid & (np.abs(acc) < 1.0) & (gt_v >= 1.0)]),
                    changing=_stats(err[valid & (np.abs(acc) >= 1.0)]),
                    stopped=_stats(err[valid & (gt_v < 1.0)]),
                    stopped_settled=_stats(err[valid & settled]))
        rel = np.abs(err[valid & (gt_v > 30)]) / gt_v[valid & (gt_v > 30)]
        belt["mape_pct_when_running"] = round(float(rel.mean() * 100), 2) if rel.size else None
    else:
        belt["note"] = "uncalibrated run: belt speed is in image px/s and cannot be compared with mm/s ground truth"
    gt_stat = np.array([f["status"] for f in gt_frames])
    pr_stat = np.array([f["status"] for f in frames[:n]])
    belt["status_accuracy"] = round(float((gt_stat[warm] == pr_stat[warm]).mean()), 4) if warm.any() else None
    lat = []
    for i in range(1, n):
        if gt_stat[i] != gt_stat[i - 1]:
            target = gt_stat[i]
            j = next((k for k in range(max(0, i - 50), n) if pr_stat[k] == target and (k == 0 or pr_stat[k - 1] != target)), None)
            lat.append(dict(gt_event=f"{gt_stat[i - 1]}->{target}", t=round(float(tt[i]), 2),
                            latency_s=None if j is None else round(float(tt[j] - tt[i]), 2)))
    belt["status_transitions"] = lat

    # ---------------------------------------------------------------- object speed
    obj = dict(unit=summary["unit"])
    if calibrated:
        slip = {o["id"]: o["slip"] for o in meta["objects"]}
        by_frame = {}
        for r in tracks:
            if r["confirmed"] == "1" and r["coasting"] == "0" and r["speed"] != "" and r["x_mm"] != "":
                by_frame.setdefault(int(r["frame"]), []).append(r)
        errs, gts, accs, slip_rows, sett = [], [], [], [], []
        for fi, rows in by_frame.items():
            if fi >= n:
                continue
            g_objs = gt_frames[fi]["objects"]
            if not g_objs:
                continue
            gxy = np.array([[o["x_mm"], o["y_mm"]] for o in g_objs])
            for r in rows:
                d = np.hypot(gxy[:, 0] - float(r["x_mm"]), gxy[:, 1] - float(r["y_mm"]))
                k = int(np.argmin(d))
                if d[k] > match_mm:
                    continue
                g = g_objs[k]
                e = float(r["speed"]) - g["speed_mm_s"]
                errs.append(e)
                gts.append(g["speed_mm_s"])
                accs.append(acc[fi])
                sett.append(bool(settled[fi]))
                if slip.get(g["id"], 0) > 0 and gt_v[fi] > 30 and np.isfinite(est[fi]):
                    slip_rows.append((gt_v[fi] - g["speed_mm_s"], est[fi] - float(r["speed"])))
        errs, gts, accs, sett = np.array(errs), np.array(gts), np.array(accs), np.array(sett, bool)
        obj.update(all=_stats(errs), steady=_stats(errs[(np.abs(accs) < 1.0) & (gts >= 1)]) if errs.size else {},
                   changing=_stats(errs[np.abs(accs) >= 1.0]) if errs.size else {},
                   stopped=_stats(errs[gts < 1]) if errs.size else {},
                   stopped_settled=_stats(errs[sett]) if errs.size else {})
        run_mask = gts > 30
        if run_mask.any():
            rel = np.abs(errs[run_mask]) / gts[run_mask]
            obj["mape_pct_when_running"] = round(float(rel.mean() * 100), 2)
            obj["within_5pct"] = round(float((rel <= 0.05).mean()), 4)
            obj["within_10pct"] = round(float((rel <= 0.10).mean()), 4)
        if slip_rows:
            s = np.array(slip_rows)
            obj["slipping_objects"] = dict(
                n=len(s), gt_mean_belt_minus_object=round(float(s[:, 0].mean()), 2),
                est_mean_belt_minus_object=round(float(s[:, 1].mean()), 2),
                note="objects that move slower than the belt: object and belt speed are measured independently")
    else:
        obj["note"] = "uncalibrated run: object speeds are in image px/s (not comparable with mm/s ground truth)"

    res = dict(scenario=meta["scenario"], seed=meta.get("seed"), frames_evaluated=n, duration_s=round(t_end, 2),
               mode=summary["mode"], counting=counting, belt_speed=belt, object_speed=obj, timing=summary["timing"])
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def print_report(r: dict) -> None:
    c, b, o, tm = r["counting"], r["belt_speed"], r["object_speed"], r["timing"]
    print(f"\n=== {r['scenario']} ({r['frames_evaluated']} frames, {r['duration_s']} s, {r['mode']}) ===")
    for lab, cc in (("adjusted", c), ("raw", c["raw"])):
        print(f"Count {lab:8s}: GT {cc['gt_count']} | predicted {cc['predicted_count']} | TP {cc['tp']} FP {cc['fp']} "
              f"FN {cc['fn']} dup {cc['duplicates']} | P {cc['precision']:.3f} R {cc['recall']:.3f} F1 {cc['f1']:.3f}")
    print(f"           recall by group: {c['recall_by_group']}")
    if c["missed"]:
        print(f"           missed: {c['missed']}")
    if c["false"]:
        print(f"           false : {c['false']}")
    if "all" in b:
        print(f"Belt     : MAE {b['all'].get('mae')} {b['unit']} (steady {b['steady'].get('mae')}, changing "
              f"{b['changing'].get('mae')}, stopped {b['stopped'].get('mae')}, stopped>0.5s {b['stopped_settled'].get('mae')}) | MAPE running {b['mape_pct_when_running']} %")
    print(f"Status   : accuracy {b['status_accuracy']} | transitions {b['status_transitions']}")
    if "all" in o:
        print(f"Objects  : MAE {o['all'].get('mae')} {o['unit']} (median {o['all'].get('median_ae')}, steady "
              f"{o['steady'].get('mae')}, changing {o['changing'].get('mae')}, stopped>0.5s {o['stopped_settled'].get('mae')}) | MAPE {o.get('mape_pct_when_running')} % "
              f"| within 10 %: {o.get('within_10pct')}")
        if "slipping_objects" in o:
            s = o["slipping_objects"]
            print(f"Slip     : belt-object GT {s['gt_mean_belt_minus_object']} vs measured {s['est_mean_belt_minus_object']} (n={s['n']})")
    print(f"Timing   : processing {tm['proc_ms_mean']} ms ({tm['proc_fps']} FPS), full loop {tm['loop_ms_mean']} ms "
          f"({tm['loop_fps']} FPS)")


def main():
    ap = argparse.ArgumentParser(description="Evaluate a run against ground truth")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--run", required=True, help="output folder of main.py")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    print_report(evaluate(a.gt, a.run, load_config(a.config)))


if __name__ == "__main__":
    main()
