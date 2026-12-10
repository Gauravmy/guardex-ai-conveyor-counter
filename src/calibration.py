"""
Geometry / calibration.

Two operating modes
-------------------
1. CALIBRATED  (calibration.enabled = true and 4 image points given)
   The 4 points are the corners of a rectangle of known size on the belt plane.
   A homography maps the off-angle camera image to a top-down ("bird's-eye")
   view where every pixel has the same physical size (1 / px_per_mm mm).
   -> distances and speeds are reported in mm and mm/s.
   A thin strip above/below the belt (rails, frame) is kept in the view: it
   never moves, so any motion measured there is camera shake.

2. UNCALIBRATED (fallback)
   The image is only cropped to an optional ROI polygon and downscaled.
   No perspective correction, no physical scale -> speeds are reported in
   pixels/second of the ORIGINAL image. We never pretend that px == mm.

Both modes are expressed as a 3x3 matrix `H` (image -> processing view), so the
rest of the pipeline does not care which mode is active.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class Geometry:
    def __init__(self, cfg: dict, frame_size: tuple[int, int], force_uncalibrated: bool = False):
        """frame_size = (width, height) of the incoming camera frames."""
        self.frame_w, self.frame_h = frame_size
        cal = cfg.get("calibration", {}) or {}
        pts = cal.get("image_points")
        self.calibrated = bool(cal.get("enabled")) and pts is not None and not force_uncalibrated

        if self.calibrated:
            self._init_calibrated(cal)
        else:
            self._init_uncalibrated(cfg.get("uncalibrated", {}) or {})

        self.H_inv = np.linalg.inv(self.H)
        self.perp = np.array([-self.direction[1], self.direction[0]], dtype=np.float32)
        self._init_along_coordinates()

    # ------------------------------------------------------------------ setup
    def _init_calibrated(self, cal: dict) -> None:
        src = np.array(cal["image_points"], dtype=np.float32)
        if src.shape != (4, 2):
            raise ValueError("calibration.image_points must be 4 [x, y] points")
        ref = cal.get("reference_resolution")
        if ref:  # points clicked at another resolution -> rescale
            src[:, 0] *= self.frame_w / float(ref[0])
            src[:, 1] *= self.frame_h / float(ref[1])

        ppm = float(cal.get("px_per_mm", 0.5))
        length_mm = float(cal["length_mm"])
        width_mm = float(cal["width_mm"])
        if length_mm <= 0 or width_mm <= 0 or ppm <= 0:
            raise ValueError("calibration length/width/px_per_mm must be > 0")
        margin = int(round(float(cal.get("margin_mm", 0)) * ppm))

        self.view_w = int(round(length_mm * ppm))
        self.belt_h = int(round(width_mm * ppm))
        self.margin_px = margin
        self.view_h = self.belt_h + 2 * margin
        dst = np.array([[0, margin], [self.view_w, margin],
                        [self.view_w, margin + self.belt_h], [0, margin + self.belt_h]], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(src, dst)

        self.roi_mask = np.zeros((self.view_h, self.view_w), np.uint8)
        self.roi_mask[margin:margin + self.belt_h, :] = 255
        # static strip = rails, with a small gap to the belt edge
        self.static_mask = None
        if margin >= 6:
            self.static_mask = np.zeros_like(self.roi_mask)
            gap = max(2, margin // 4)
            self.static_mask[: margin - gap, :] = 255
            self.static_mask[margin + self.belt_h + gap:, :] = 255

        self.direction = np.array([1.0, 0.0], dtype=np.float32)
        self.px_per_mm_size = ppm           # for size thresholds
        self.units_per_px = 1.0 / ppm       # reported unit (mm) per view pixel
        self.unit = "mm"
        self.mode = "calibrated (mm/s)"

    def _init_uncalibrated(self, unc: dict) -> None:
        s = float(unc.get("proc_scale", 0.5))
        poly = unc.get("roi_polygon")
        if poly:
            poly = np.array(poly, dtype=np.float32)
            x0, y0 = np.floor(poly.min(axis=0))
            x1, y1 = np.ceil(poly.max(axis=0))
        else:
            x0, y0, x1, y1 = 0, 0, self.frame_w, self.frame_h
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.frame_w, x1), min(self.frame_h, y1)
        self.view_w = max(16, int(round((x1 - x0) * s)))
        self.view_h = max(16, int(round((y1 - y0) * s)))
        # crop + scale as a 3x3 matrix
        self.H = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]], dtype=np.float64)

        self.roi_mask = np.zeros((self.view_h, self.view_w), np.uint8)
        if poly is not None and len(poly) >= 3:
            vp = cv2.perspectiveTransform(poly.reshape(-1, 1, 2), self.H).reshape(-1, 2)
            cv2.fillPoly(self.roi_mask, [np.round(vp).astype(np.int32)], 255)
        else:
            self.roi_mask[:] = 255
        self.static_mask = None
        self.margin_px = 0
        self.belt_h = self.view_h

        ang = math.radians(float(unc.get("belt_direction_deg", 0.0)))
        self.direction = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
        self.px_per_mm_size = float(unc.get("size_px_per_mm", 0.4))
        self.units_per_px = 1.0 / s          # original-image pixels per view pixel
        self.unit = "px"
        self.mode = "UNCALIBRATED (px/s)"

    def _init_along_coordinates(self) -> None:
        """Along-belt coordinate s = dot(p, direction) for every ROI pixel.
        Used for the counting line and for the entry/exit zones."""
        ys, xs = np.nonzero(self.roi_mask)
        s = xs * self.direction[0] + ys * self.direction[1]
        self.s_min, self.s_max = float(s.min()), float(s.max())

    # ---------------------------------------------------------------- helpers
    def mm_to_px(self, mm: float) -> float:
        """Convert a size threshold from mm to processing-view pixels."""
        return float(mm) * self.px_per_mm_size

    def mm2_to_px2(self, mm2: float) -> float:
        return float(mm2) * self.px_per_mm_size ** 2

    def along(self, x: float, y: float) -> float:
        return float(x * self.direction[0] + y * self.direction[1])

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, self.H, (self.view_w, self.view_h), flags=cv2.INTER_LINEAR)

    def to_image(self, pts_view: np.ndarray) -> np.ndarray:
        """Map Nx2 processing-view points back to camera-image points."""
        pts = np.asarray(pts_view, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def view_to_world(self, x: float, y: float) -> tuple[float, float] | tuple[None, None]:
        """Processing-view px -> belt mm (calibrated only)."""
        if not self.calibrated:
            return None, None
        return x * self.units_per_px, (y - self.margin_px) * self.units_per_px

    def edge_zone_mask(self, edge_px: float) -> np.ndarray:
        """ROI pixels close to the upstream/downstream end of the ROI.
        A blob touching this zone is only partially visible -> its centroid is
        biased, so it is not used for speed estimation."""
        h, w = self.roi_mask.shape
        yy, xx = np.mgrid[0:h, 0:w]
        s = xx * self.direction[0] + yy * self.direction[1]
        zone = (s <= self.s_min + edge_px) | (s >= self.s_max - edge_px)
        if not self.calibrated:
            # tilted / irregular polygons: also the polygon boundary near the ends
            k = max(3, int(edge_px) | 1)
            inner = cv2.erode(self.roi_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
            ends = (s <= self.s_min + 0.15 * (self.s_max - self.s_min)) | \
                   (s >= self.s_max - 0.15 * (self.s_max - self.s_min))
            zone |= (inner == 0) & ends
        return ((zone & (self.roi_mask > 0)) * 255).astype(np.uint8)

    def count_line_view(self, fraction: float) -> tuple[float, np.ndarray]:
        """Return the along-coordinate of the counting line and 2 endpoints (view px)."""
        if self.calibrated:
            # physical position: fraction of the calibrated belt length (view_w px = length_mm)
            s_line = fraction * self.view_w
        else:
            s_line = self.s_min + fraction * (self.s_max - self.s_min)
        c = self.direction * s_line
        # extend the perpendicular line across the whole view
        ext = float(max(self.view_w, self.view_h))
        p0 = c - self.perp * ext
        p1 = c + self.perp * ext
        # clip to the ROI vertically (calibrated: belt rows)
        if self.calibrated:
            p0 = np.array([s_line, self.margin_px], np.float32)
            p1 = np.array([s_line, self.margin_px + self.belt_h], np.float32)
        else:
            ok, a, b = cv2.clipLine((0, 0, self.view_w, self.view_h),
                                    tuple(int(v) for v in p0), tuple(int(v) for v in p1))
            if ok:
                p0, p1 = np.array(a, np.float32), np.array(b, np.float32)
        return s_line, np.stack([p0, p1])
