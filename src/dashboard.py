"""OpenCV live dashboard: overlays drawn on the original camera frame."""
from __future__ import annotations

import cv2
import numpy as np

from calibration import Geometry

GREEN = (80, 220, 80)
RED = (60, 60, 235)
YELLOW = (0, 220, 255)
CYAN = (255, 220, 0)
WHITE = (245, 245, 245)
GREY = (170, 170, 170)
ORANGE = (0, 150, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, org, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, txt, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)   # outline for readability
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


class Dashboard:
    def __init__(self, cfg: dict, geom: Geometry, line_pts_view: np.ndarray):
        d = cfg.get("dashboard", {}) or {}
        self.geom = geom
        self.inset = bool(d.get("inset", True))
        self.inset_w = int(d.get("inset_width", 300))
        self.show_mask = bool(d.get("show_mask", True))
        self.line_img = geom.to_image(line_pts_view).astype(np.int32)
        # ROI outline in the camera image (for the operator)
        h, w = geom.roi_mask.shape
        cnts, _ = cv2.findContours(geom.roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.roi_img = [geom.to_image(c.reshape(-1, 2).astype(np.float32)).astype(np.int32) for c in cnts]
        self.flash_until = -1.0
        self.unit = geom.unit + "/s"

    def draw(self, frame, tracks, belt, total, fps, t, view=None, fg_mask=None, new_count=False):
        out = frame.copy()
        geom = self.geom
        cv2.polylines(out, self.roi_img, True, GREY, 1, cv2.LINE_AA)

        # counting line (flashes when something is counted)
        if new_count:
            self.flash_until = t + 0.4
        lc = GREEN if t <= self.flash_until else YELLOW
        cv2.line(out, tuple(self.line_img[0]), tuple(self.line_img[1]), lc, 3 if t <= self.flash_until else 2, cv2.LINE_AA)
        _text(out, "COUNT LINE", tuple(self.line_img[0] + np.array([-45, -8])), 0.45, lc)

        # tracks
        for tr in tracks:
            if not tr.confirmed:
                continue
            col = CYAN if not tr.counted else GREEN
            if tr.coasting:
                col = ORANGE
            cnt = geom.to_image(tr.det.contour.astype(np.float32)).astype(np.int32)
            if not tr.coasting:
                cv2.polylines(out, [cnt], True, col, 2, cv2.LINE_AA)
            c = geom.to_image(np.array([[tr.cx, tr.cy]], np.float32))[0]
            cv2.circle(out, (int(c[0]), int(c[1])), 3, col, -1, cv2.LINE_AA)
            if len(tr.trail) > 2:
                tp = geom.to_image(np.array(tr.trail, np.float32)).astype(np.int32)
                cv2.polylines(out, [tp], False, col, 1, cv2.LINE_AA)
            sp = "--" if tr.speed is None else f"{tr.speed:.0f} {self.unit}"
            label = f"#{tr.tid} {sp}" + (" (coast)" if tr.coasting else "")
            top = cnt[:, 1].min() if len(cnt) else int(c[1])
            _text(out, label, (int(cnt[:, 0].min()) if len(cnt) else int(c[0]), int(top) - 6), 0.45, col)

        # info panel
        ph, pw = 150, 290
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (pw, ph), (20, 20, 20), -1)
        out[:ph, :pw] = cv2.addWeighted(overlay[:ph, :pw], 0.65, out[:ph, :pw], 0.35, 0)
        _text(out, f"TOTAL COUNT: {total}", (10, 28), 0.75, YELLOW, 2)
        bs = "--" if belt.speed is None else f"{belt.speed:6.1f} {self.unit}"
        _text(out, f"BELT SPEED: {bs}", (10, 56), 0.55)
        st_col = GREEN if belt.status == "RUNNING" else RED if belt.status == "STOPPED" else GREY
        _text(out, f"STATUS: {belt.status}", (10, 82), 0.6, st_col, 2)
        tex = "  LOW TEXTURE" if belt.low_texture else ""
        _text(out, f"FPS: {fps:5.1f}   pts: {belt.n_points}{tex}", (10, 106), 0.5, WHITE if not tex else ORANGE)
        n_act = sum(1 for tr in tracks if tr.confirmed)
        _text(out, f"Tracks: {n_act}   t = {t:6.2f}s", (10, 128), 0.5, GREY)
        _text(out, f"Mode: {geom.mode}", (10, 146), 0.4, GREY)

        # inset: rectified processing view + mask
        if self.inset and view is not None:
            ins = view.copy()
            if self.show_mask and fg_mask is not None:
                tint = np.zeros_like(ins)
                tint[fg_mask > 0] = (0, 200, 0)
                ins = cv2.addWeighted(ins, 1.0, tint, 0.45, 0)
            for tr in tracks:
                if tr.confirmed:
                    cv2.circle(ins, (int(tr.cx), int(tr.cy)), 3, YELLOW, -1)
            if belt.belt_points is not None:
                for p, d in zip(belt.belt_points[::3], belt.belt_flow[::3]):
                    cv2.arrowedLine(ins, tuple(np.int32(p - d * 3)), tuple(np.int32(p)), (255, 120, 0), 1, tipLength=0.4)
            s = self.inset_w / ins.shape[1]
            ins = cv2.resize(ins, (self.inset_w, max(1, int(ins.shape[0] * s))))
            # a strip BELOW the camera image, so the operator's view is never covered
            ih, iw = ins.shape[:2]
            strip = np.full((ih + 30, out.shape[1], 3), 28, np.uint8)
            strip[22:22 + ih, 8:8 + iw] = ins
            _text(strip, "processing view (rectified, green = object mask, blue = belt flow)" if geom.calibrated
                  else "processing view (green = object mask, blue = belt flow)", (8, 16), 0.42)
            x = iw + 30
            _text(strip, "Legend:", (x, 44), 0.45, GREY)
            _text(strip, "cyan  = tracked, not yet counted", (x, 66), 0.45, CYAN)
            _text(strip, "green = counted", (x, 88), 0.45, GREEN)
            _text(strip, "orange = coasting (detection missed)", (x, 110), 0.45, ORANGE)
            _text(strip, f"speeds in {self.unit}", (x, 132), 0.45, GREY)
            out = np.vstack([out, strip])
        return out
