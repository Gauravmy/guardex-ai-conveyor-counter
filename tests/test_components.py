"""
Component tests with synthetic inputs whose correct answer is known exactly.
No pytest needed:   python tests/test_components.py      (pytest also works)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from belt_speed import BeltSpeedEstimator          # noqa: E402
from calibration import Geometry                   # noqa: E402
from detector import Detection, ObjectDetector     # noqa: E402
from speed_estimator import ObjectSpeedEstimator   # noqa: E402
from tracker import CentroidTracker                # noqa: E402
from utils import load_config                      # noqa: E402

CFG = load_config()


def cfg_uncal():
    c = copy.deepcopy(CFG)
    c["calibration"]["enabled"] = False
    return c


# ----------------------------------------------------------------------------- geometry
def test_geometry_maps_calibration_points_to_rectangle():
    g = Geometry(CFG, (960, 540))
    pts = np.array(CFG["calibration"]["image_points"], np.float32).reshape(-1, 1, 2)
    v = cv2.perspectiveTransform(pts, g.H).reshape(-1, 2)
    m = g.margin_px
    exp = np.array([[0, m], [g.view_w, m], [g.view_w, m + g.belt_h], [0, m + g.belt_h]], np.float32)
    assert np.allclose(v, exp, atol=1e-3), v
    assert g.unit == "mm" and abs(g.units_per_px - 2.0) < 1e-9          # 0.5 px/mm -> 2 mm/px
    back = g.to_image(v)
    assert np.allclose(back, pts.reshape(-1, 2), atol=1e-2)


def test_geometry_uncalibrated_fallback_is_pixels():
    g = Geometry(cfg_uncal(), (960, 540))
    assert g.unit == "px" and not g.calibrated
    assert abs(g.units_per_px - 2.0) < 1e-9                              # proc_scale 0.5 -> 2 image px per view px


# ----------------------------------------------------------------------------- object speed
def test_speed_estimator_constant_velocity():
    est = ObjectSpeedEstimator(CFG, units_per_px=2.0, direction=np.array([1.0, 0.0]))
    rng = np.random.default_rng(0)
    for i in range(40):                                                  # 3 px/frame at 25 fps, +-0.5 px noise
        t = i / 25
        est.add(t, 10 + 3 * i + rng.uniform(-0.5, 0.5), 50 + rng.uniform(-0.5, 0.5))
    assert abs(est.speed - 3 * 25 * 2.0) < 6.0, est.speed                  # 150 mm/s


def test_speed_estimator_stopped_object():
    est = ObjectSpeedEstimator(CFG, 2.0, np.array([1.0, 0.0]))
    for i in range(30):
        est.add(i / 25, 100.0, 50.0)
    assert abs(est.speed) < 1e-6


# ----------------------------------------------------------------------------- tracker / counting
def _det(x, y, w=30, h=30, partial=False):
    cnt = np.array([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]], np.int32)
    return Detection(x, y, (int(x - w / 2), int(y - h / 2), w, h), float(w * h), cnt, partial)


def _run_track(xs, dx_per_frame, y=120, drop=()):
    g = Geometry(CFG, (960, 540))
    tr = CentroidTracker(CFG, g)
    ids = set()
    for i, x in enumerate(xs):
        dets = [] if i in drop else [_det(x, y)]
        tr.update(dets, np.array([dx_per_frame, 0], np.float32), np.zeros(2, np.float32), True, i / 25, i)
        ids |= {t.tid for t in tr.tracks if t.confirmed}
    return tr, ids


def test_tracker_counts_one_crossing_once():
    tr, ids = _run_track([200 + 5 * i for i in range(60)], 5)           # crosses the line at x = 330
    assert tr.total == 1 and len(ids) == 1, (tr.total, ids)


def test_tracker_jitter_around_line_counts_once():
    line = Geometry(CFG, (960, 540)).s_min + 0.55 * 599
    xs = [line - 40 + 4 * i for i in range(10)] + [line + (3 if i % 2 else -3) for i in range(30)] + [line + 10 + 4 * i for i in range(10)]
    tr, _ = _run_track(xs, 0.0)
    assert tr.total == 1, tr.total


def test_tracker_recovers_after_dropout_same_id():
    xs = [150 + 5 * i for i in range(60)]
    tr, ids = _run_track(xs, 5, drop=set(range(20, 28)))               # 8 missing frames
    assert tr.total == 1 and len(ids) == 1, (tr.total, ids)


def test_tracker_born_after_line_not_counted():
    tr, _ = _run_track([450 + 5 * i for i in range(20)], 5)
    assert tr.total == 0


def test_tracker_two_objects_side_by_side():
    g = Geometry(CFG, (960, 540))
    tr = CentroidTracker(CFG, g)
    for i in range(60):
        x = 200 + 5 * i
        tr.update([_det(x, 70), _det(x + 10, 170)], np.array([5, 0], np.float32), np.zeros(2, np.float32), True, i / 25, i)
    assert tr.total == 2, tr.total


# ----------------------------------------------------------------------------- detector
def _belt_view(g, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros((g.view_h, g.view_w, 3), np.uint8)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (g.view_h, g.view_w)).astype(np.float32), (0, 0), 1.5) * 14
    v[:] = np.clip(np.array([62, 66, 64], np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    v[: g.margin_px] = (150, 152, 158)
    v[g.margin_px + g.belt_h:] = (150, 152, 158)
    return v


def test_detector_separates_two_touching_boxes():
    g = Geometry(CFG, (960, 540))
    v = _belt_view(g)
    cv2.rectangle(v, (200, 80), (260, 130), (40, 40, 200), -1)          # red box
    cv2.rectangle(v, (261, 100), (320, 160), (190, 100, 35), -1)        # blue box, touching, offset
    det = ObjectDetector(CFG, g)
    dets, _, _ = det.detect(v)
    assert len(dets) == 2, [d.bbox for d in dets]


def test_detector_two_touching_circles():
    g = Geometry(CFG, (960, 540))
    v = _belt_view(g)
    cv2.circle(v, (250, 120), 30, (60, 160, 70), -1)
    cv2.circle(v, (308, 125), 30, (60, 160, 70), -1)                    # same colour: geometry only
    dets, _, _ = ObjectDetector(CFG, g).detect(v)
    assert len(dets) == 2, len(dets)


def test_detector_box_with_label_stays_one_object():
    g = Geometry(CFG, (960, 540))
    v = _belt_view(g)
    cv2.rectangle(v, (200, 80), (300, 150), (75, 135, 185), -1)
    cv2.rectangle(v, (210, 90), (245, 115), (235, 235, 235), -1)        # white label inside
    dets, _, _ = ObjectDetector(CFG, g).detect(v)
    assert len(dets) == 1, len(dets)


def test_detector_ignores_shadow():
    g = Geometry(CFG, (960, 540))
    v = _belt_view(g).astype(np.float32)
    v[90:150, 200:300] *= 0.70                                          # 30 % darker region, same chroma
    dets, _, _ = ObjectDetector(CFG, g).detect(v.astype(np.uint8))
    assert len(dets) == 0, len(dets)


# ----------------------------------------------------------------------------- belt speed
def _shift_sequence(shift_px, n=12):
    g = Geometry(CFG, (960, 540))
    base = cv2.cvtColor(_belt_view(g, seed=3), cv2.COLOR_BGR2GRAY)
    wide = np.tile(base, (1, 3))
    frames = []
    for i in range(n):
        off = int(round(i * shift_px))
        frames.append(np.ascontiguousarray(wide[:, g.view_w - off: 2 * g.view_w - off]))
    # rails are static: restore them in every frame
    for f in frames:
        f[: g.margin_px] = base[: g.margin_px]
        f[g.margin_px + g.belt_h:] = base[g.margin_px + g.belt_h:]
    return g, frames


def test_belt_speed_known_shift():
    g, frames = _shift_sequence(4.0)                                    # 4 px/frame = 8 mm/frame = 200 mm/s
    be = BeltSpeedEstimator(CFG, g)
    empty = np.zeros(g.roi_mask.shape, np.uint8)
    for i, f in enumerate(frames):
        st = be.update(f, empty, i / 25, 1 / 25)
    assert abs(st.raw_speed - 200.0) < 4.0, st.raw_speed
    assert st.status == "RUNNING"


def test_belt_speed_stopped():
    g, frames = _shift_sequence(0.0, n=25)
    be = BeltSpeedEstimator(CFG, g)
    empty = np.zeros(g.roi_mask.shape, np.uint8)
    for i, f in enumerate(frames):
        st = be.update(f, empty, i / 25, 1 / 25)
    assert abs(st.speed) < 1.0 and st.status == "STOPPED", (st.speed, st.status)


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
