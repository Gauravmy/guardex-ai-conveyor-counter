"""
Conveyor BELT speed - measured independently of the objects.

Method: sparse Lucas-Kanade optical flow on belt texture
    * Shi-Tomasi corners are detected on the previous frame, ONLY on belt pixels
      that are not covered by (dilated) objects -> the measurement does not
      use the objects at all, and still works when the belt is empty.
    * Points are tracked to the current frame with pyramidal LK, then back
      again (forward-backward check); inconsistent points are dropped.
    * The belt is a rigid surface translating along one axis, so its motion is
      one number: the MEDIAN of the along-belt displacements (robust to outliers),
      after a MAD-based outlier rejection.
    * Camera shake: the same is done on the static strip (rails). Its motion is
      camera motion and is subtracted.
    * Status RUNNING / STOPPED uses the mean raw speed over a short window, two
      thresholds + hold times (hysteresis), so it does not flicker around zero.

Why sparse LK and not dense Farneback?  ~150 points instead of every pixel
(10-50x cheaper) and a rigid translation does not need a dense field.
Why not phase correlation?  It would also "see" the objects, which ride on the
belt; masking out objects is natural with sparse features.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from calibration import Geometry
from utils import odd


@dataclass
class BeltState:
    speed: float | None            # smoothed belt speed (unit/s), None until first measurement
    raw_speed: float | None        # this frame's (unsmoothed) speed
    status: str                    # RUNNING / STOPPED / UNKNOWN
    n_points: int                  # inlier belt features used
    low_texture: bool
    disp_view: np.ndarray          # raw image-space belt displacement this frame (view px, 2D) - for tracking
    cam_offset: np.ndarray         # accumulated camera-shake offset (view px, 2D)
    belt_points: np.ndarray | None = None   # for debug drawing (Nx2 current positions)
    belt_flow: np.ndarray | None = None


class BeltSpeedEstimator:
    def __init__(self, cfg: dict, geom: Geometry):
        c = cfg.get("belt_speed", {}) or {}
        self.geom = geom
        self.max_feat = int(c.get("max_features", 160))
        self.quality = float(c.get("feature_quality", 0.01))
        self.min_dist = int(c.get("feature_min_distance_px", 6))
        win = odd(c.get("lk_window_px", 15), 5)
        self.lk = dict(winSize=(win, win), maxLevel=int(c.get("lk_levels", 3)),
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                       minEigThreshold=float(c.get("min_eig_threshold", 1e-3)))
        self.feature_mode = str(c.get("feature_mode", "grid"))
        self.stride = max(2, int(c.get("grid_stride_px", 6)))
        self.rng = np.random.default_rng(0)
        self.fb_max = float(c.get("fb_max_error_px", 0.8))
        self.min_points = int(c.get("min_points", 10))
        self.dilate_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (odd(2 * geom.mm_to_px(c.get("object_mask_dilate_mm", 14)), 3),) * 2)
        self.shake_comp = bool(c.get("camera_shake_compensation", True)) and geom.static_mask is not None
        self.alpha = float(c.get("smoothing_alpha", 0.35))
        self.stop_speed = float(c.get("stop_speed", 6.0))
        self.start_speed = float(c.get("start_speed", 12.0))
        self.stop_hold = float(c.get("stop_hold_s", 0.4))
        self.start_hold = float(c.get("start_hold_s", 0.2))
        self.status_window = float(c.get("status_window_s", 0.4))
        self.raw_hist: deque = deque()
        # belt feature mask: ROI minus a 4 px border (LK windows must stay on the belt)
        self.belt_mask = cv2.erode(geom.roi_mask, np.ones((9, 9), np.uint8))
        self.belt_grid = self._grid(self.belt_mask)
        self.static_grid = self._grid(geom.static_mask) if geom.static_mask is not None else None

        self.prev_gray = None
        self.prev_obj_mask = None
        self.speed = None
        self.status = "UNKNOWN"
        self._cand_since = None
        self.cam_offset = np.zeros(2, np.float32)
        self.last_disp = np.zeros(2, np.float32)

    # ------------------------------------------------------------------ flow
    def _grid(self, mask: np.ndarray) -> np.ndarray:
        """All grid points (stride px) inside a static mask - computed once."""
        ys, xs = np.nonzero(mask[:: self.stride, :: self.stride])
        return np.stack([xs * self.stride, ys * self.stride], 1).astype(np.float32)

    def _select_points(self, prev, mask, grid):
        """Pick points to track.
        'gftt' : Shi-Tomasi corners (classic, ~4 ms on this CPU)
        'grid' : random subset of a fixed grid inside the mask (~0.1 ms); untextured
                 points are rejected later by LK's min-eigenvalue test and the
                 forward-backward check, so quality is kept at a fraction of the cost."""
        if self.feature_mode == "gftt":
            return cv2.goodFeaturesToTrack(prev, self.max_feat, self.quality, self.min_dist, mask=mask, blockSize=7)
        ok = mask[grid[:, 1].astype(np.int32), grid[:, 0].astype(np.int32)] > 0
        pts = grid[ok]
        if len(pts) > self.max_feat:
            pts = pts[self.rng.choice(len(pts), self.max_feat, replace=False)]
        return pts.reshape(-1, 1, 2) if len(pts) else None

    def _median_flow(self, prev, curr, mask, grid=None):
        """Median 2D displacement of good features inside `mask`. Returns (disp, n, p1, d) or (None, 0, ...)."""
        p0 = self._select_points(prev, mask, grid)
        if p0 is None or len(p0) < 3:
            return None, 0, None, None
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p0, None, **self.lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(curr, prev, p1, None, **self.lk)
        fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_max)
        if good.sum() < 3:
            return None, int(good.sum()), None, None
        a = p0.reshape(-1, 2)[good]
        b = p1.reshape(-1, 2)[good]
        d = b - a
        # robust outlier rejection on the along-belt component
        along = d @ self.geom.direction
        med = np.median(along)
        mad = np.median(np.abs(along - med)) * 1.4826
        keep = np.abs(along - med) <= 3.0 * mad + 0.25
        d, b = d[keep], b[keep]
        return np.median(d, axis=0).astype(np.float32), int(keep.sum()), b, d

    def _fit_shake(self, pts: np.ndarray, flow: np.ndarray):
        """Return (y0, d0, y1, d1): median shake of the top and bottom static strips at their mean rows."""
        mid = self.geom.view_h / 2.0
        top, bot = pts[:, 1] < mid, pts[:, 1] >= mid
        if top.sum() >= 3 and bot.sum() >= 3:
            return (float(pts[top, 1].mean()), np.median(flow[top], axis=0),
                    float(pts[bot, 1].mean()), np.median(flow[bot], axis=0))
        d = np.median(flow, axis=0)
        return (0.0, d, 1.0, d)

    @staticmethod
    def _shake_at(model, ys: np.ndarray) -> np.ndarray:
        if model is None:
            return np.zeros((len(ys), 2), np.float32)
        y0, d0, y1, d1 = model
        w = np.clip((ys - y0) / max(1e-6, y1 - y0), -0.5, 1.5)[:, None]
        return ((1 - w) * d0[None, :] + w * d1[None, :]).astype(np.float32)

    # ------------------------------------------------------------------ update
    def update(self, gray: np.ndarray, obj_mask: np.ndarray, t: float, dt: float) -> BeltState:
        if self.prev_gray is None or dt <= 0:
            self.prev_gray, self.prev_obj_mask = gray, obj_mask
            return BeltState(self.speed, None, self.status, 0, False, np.zeros(2, np.float32), self.cam_offset.copy())

        # features must be on the belt and away from objects in BOTH frames
        blocked = cv2.dilate(cv2.bitwise_or(self.prev_obj_mask, obj_mask), self.dilate_k)
        mask = cv2.bitwise_and(self.belt_mask, cv2.bitwise_not(blocked))
        disp, n, pts, flow = self._median_flow(self.prev_gray, gray, mask, self.belt_grid)

        # camera shake model: displacement of the static rails as a LINEAR function of the row.
        # After the perspective warp an image shift moves the far rail less than the near rail,
        # so one global shift is not enough (it left +-15 mm/s of noise while stopped).
        cam_model = None
        if self.shake_comp:
            cam_d, n_s, s_pts, s_flow = self._median_flow(self.prev_gray, gray, self.geom.static_mask, self.static_grid)
            if cam_d is not None and n_s >= 5:
                cam_model = self._fit_shake(s_pts, s_flow)
        yc = self.geom.view_h / 2.0
        cam = self._shake_at(cam_model, np.array([yc]))[0]
        self.cam_offset += cam

        low_texture = disp is None or n < self.min_points
        raw = None
        if not low_texture:
            self.last_disp = disp
            # belt motion relative to the camera mount, shake removed per feature row
            rel = flow - self._shake_at(cam_model, pts[:, 1])
            belt_rel = float(np.median(rel @ self.geom.direction))
            raw = belt_rel * self.geom.units_per_px / dt
            self.speed = raw if self.speed is None else (1 - self.alpha) * self.speed + self.alpha * raw
        # (low texture: keep last speed and last displacement - documented limitation)

        self._update_status(t, raw)
        self.prev_gray, self.prev_obj_mask = gray, obj_mask
        return BeltState(self.speed, raw, self.status, n, low_texture,
                         (self.last_disp if not low_texture else self.last_disp).copy(),
                         self.cam_offset.copy(), pts, flow)

    def _update_status(self, t: float, raw: float | None) -> None:
        """RUNNING / STOPPED with hysteresis.
        The decision uses the MEAN of the raw belt speed over the last `status_window_s`
        (zero-mean flow noise averages out ~sqrt(N)), compared with two thresholds
        (stop_speed < start_speed) and a hold time before the status flips."""
        if raw is not None:
            self.raw_hist.append((t, raw))
        while self.raw_hist and t - self.raw_hist[0][0] > self.status_window:
            self.raw_hist.popleft()
        if not self.raw_hist:
            return
        v = abs(float(np.mean([r for _, r in self.raw_hist])))
        if self.status in ("RUNNING", "UNKNOWN") and v < self.stop_speed:
            want, hold = "STOPPED", self.stop_hold
        elif self.status in ("STOPPED", "UNKNOWN") and v > self.start_speed:
            want, hold = "RUNNING", self.start_hold
        else:
            self._cand_since = None
            return
        if self.status == "UNKNOWN":
            self.status = want
            return
        if self._cand_since is None:
            self._cand_since = t
        if t - self._cand_since >= hold:
            self.status = want
            self._cand_since = None

    @property
    def moving(self) -> bool:
        return self.status != "STOPPED"
