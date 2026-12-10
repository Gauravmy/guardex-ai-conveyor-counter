"""
Calibration helper: click 4 points of a known rectangle on the belt plane.

    python src/calibrate.py --video samples/full_demo.mp4 --length-mm 1200 --width-mm 400
    python src/calibrate.py --webcam 0 --length-mm 500 --width-mm 300 --out config_cam0.yaml

Click order: upstream-far, downstream-far, downstream-near, upstream-near
(TL, TR, BR, BL when objects move left -> right). Use a measured reference such
as tape marks on the belt frame, or a sheet of A3 paper laid on the belt.
Keys: r = reset points, Enter = accept, q / Esc = abort.

Non-interactive check of given points (writes a rectified preview image):
    python src/calibrate.py --video samples/full_demo.mp4 --points "180,170 830,140 900,440 70,475" \
                        --length-mm 1200 --width-mm 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibration import Geometry
from utils import PROJECT_DIR, ensure_dir, load_config

ORDER = ["upstream-far (TL)", "downstream-far (TR)", "downstream-near (BR)", "upstream-near (BL)"]


def grab_frame(video, webcam):
    cap = cv2.VideoCapture(str(video) if video else int(webcam))
    if not cap.isOpened():
        raise RuntimeError("cannot open source")
    ok, frame = None, None
    for _ in range(5):                       # webcams need a few frames for exposure
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("source returned no frame")
    return frame


def click_points(frame):
    pts = []
    win = "calibration - click 4 points (r = reset, Enter = accept)"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, np.int32)], len(pts) == 4, (0, 255, 0), 1)
        msg = f"click: {ORDER[len(pts)]}" if len(pts) < 4 else "Enter = accept, r = reset"
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k in (27, ord("q")):
            cv2.destroyAllWindows()
            raise SystemExit("aborted")
    cv2.destroyAllWindows()
    return pts


def main():
    ap = argparse.ArgumentParser(description="Belt-plane calibration (homography + mm scale)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--webcam", type=int)
    ap.add_argument("--length-mm", type=float, required=True, help="real distance TL->TR along the belt")
    ap.add_argument("--width-mm", type=float, required=True, help="real distance TL->BL across the belt")
    ap.add_argument("--points", default=None, help='"x,y x,y x,y x,y" (skip clicking)')
    ap.add_argument("--config", default=None, help="base config")
    ap.add_argument("--out", default=None, help="write a full config with this calibration (default: print only)")
    a = ap.parse_args()

    frame = grab_frame(a.video, a.webcam)
    h, w = frame.shape[:2]
    if a.points:
        pts = [[int(float(v)) for v in p.split(",")] for p in a.points.split()]
        if len(pts) != 4:
            sys.exit("--points needs exactly 4 points")
    else:
        pts = click_points(frame)

    cfg = load_config(a.config)
    cfg["calibration"].update(enabled=True, image_points=pts, reference_resolution=[w, h],
                              length_mm=a.length_mm, width_mm=a.width_mm)
    geom = Geometry(cfg, (w, h))
    rect = geom.rectify(frame)
    out_dir = ensure_dir(PROJECT_DIR / "outputs" / "calibration")
    cv2.imwrite(str(out_dir / "rectified_preview.jpg"), rect)
    vis = frame.copy()
    cv2.polylines(vis, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
    cv2.imwrite(str(out_dir / "calibration_points.jpg"), vis)
    print(f"scale: {1 / cfg['calibration']['px_per_mm']:.2f} mm per processing pixel, "
          f"rectified view {geom.view_w}x{geom.view_h} -> {out_dir / 'rectified_preview.jpg'}")
    snippet = {"calibration": cfg["calibration"]}
    print(yaml.safe_dump(snippet, sort_keys=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"config written to {a.out}  ->  python src/main.py --webcam 0 --config {a.out}")


if __name__ == "__main__":
    main()
