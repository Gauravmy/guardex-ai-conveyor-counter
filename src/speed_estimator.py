"""
Per-object speed estimation.

speed = slope of a least-squares line fitted to (timestamp, position) over a
short sliding window (default 0.4 s), then lightly smoothed with an EMA.

Why a line fit instead of (x_t - x_{t-1}) / dt ?
    A centroid jumps by +-1 px from frame to frame (segmentation noise). At 25 FPS
    that is +-12 px/s of noise per frame. Fitting a line over ~15 frames averages
    this out while lagging only half a window behind true speed changes.

Positions are:
    * in processing-view pixels, corrected for camera shake (cam_offset), and
    * converted with `units_per_px` -> mm/s when calibrated, image px/s otherwise.
For a partly visible object (entering / leaving the view) the centroid moves
even if the object does not, so the tracker feeds the fully visible EDGE
instead (leading edge when entering, trailing edge when leaving) and restarts
the line fit whenever the reference point changes.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class ObjectSpeedEstimator:
    def __init__(self, cfg: dict, units_per_px: float, direction: np.ndarray):
        c = cfg.get("speed", {}) or {}
        self.window = float(c.get("window_s", 0.6))
        self.min_points = int(c.get("min_points", 4))
        self.alpha = float(c.get("ema_alpha", 0.35))
        self.k = float(units_per_px)
        self.dir = np.asarray(direction, np.float64)
        self.hist: deque = deque()
        self.speed: float | None = None          # along-belt speed (signed, unit/s)
        self.speed_abs: float | None = None      # magnitude of the 2-D velocity

    def add(self, t: float, x: float, y: float) -> float | None:
        self.hist.append((t, x, y))
        while self.hist and t - self.hist[0][0] > self.window:
            self.hist.popleft()
        if len(self.hist) < self.min_points:
            return self.speed
        a = np.asarray(self.hist, np.float64)
        tt = a[:, 0] - a[:, 0].mean()
        denom = float((tt * tt).sum())
        if denom <= 1e-9:
            return self.speed
        vx = float((tt * (a[:, 1] - a[:, 1].mean())).sum() / denom)
        vy = float((tt * (a[:, 2] - a[:, 2].mean())).sum() / denom)
        v_along = (vx * self.dir[0] + vy * self.dir[1]) * self.k
        v_abs = float(np.hypot(vx, vy)) * self.k
        if self.speed is None:
            self.speed, self.speed_abs = v_along, v_abs
        else:
            self.speed = (1 - self.alpha) * self.speed + self.alpha * v_along
            self.speed_abs = (1 - self.alpha) * self.speed_abs + self.alpha * v_abs
        return self.speed

    def reset_history(self) -> None:
        """Called when a detection was suspicious (e.g. merged blob) to avoid a biased fit."""
        self.hist.clear()
