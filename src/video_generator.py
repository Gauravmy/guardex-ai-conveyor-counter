"""
Synthetic CCTV-style conveyor belt video generator WITH per-frame ground truth.

How it works
------------
* The scene is rendered top-down in "belt coordinates" (1 px = 1 mm):
  a textured rubber belt that scrolls, static metal rails on both sides and
  objects (boxes, cans, pouches, bottles) that ride on the belt.
* The top-down canvas is then warped with a homography into a 960x540 camera
  frame -> realistic off-angle perspective (far side of the belt is smaller).
* CCTV effects: lighting drift / flicker / moving shadow band / colour-temperature
  drift, vignetting, sensor noise, slight blur, small camera shake, timestamp.
* A belt speed profile (with ramps and stops) is integrated frame by frame.
  Objects move with the belt; a few "slipping" objects move slightly slower than
  the belt, so object speed and belt speed are genuinely different quantities.

Every frame's ground truth (belt speed, belt status, every object's position,
speed and image position) is written to  samples/<scenario>_gt.json.

Usage
-----
    python src/video_generator.py --scenario full_demo
    python src/video_generator.py --all
    python src/video_generator.py --scenario normal --seed 7 --out samples/normal_s7.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from utils import PROJECT_DIR, ensure_dir, load_config

# ---------------------------------------------------------------------------
# Scenario presets. speed = list of (time_s, belt_speed_mm_s) keypoints,
# linearly interpolated.  gap = (min, max) free space between objects (mm).
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, dict] = {
    "normal": dict(duration=24, speed=[(0, 150), (24, 150)], gap=(60, 240),
                   touch_prob=0.0, overlap_prob=0.0, slip_prob=0.15,
                   lighting="mild", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=11),
    "variable_speed": dict(duration=30, speed=[(0, 90), (5, 90), (9, 260), (15, 260), (19, 70), (24, 180), (30, 180)],
                           gap=(60, 240), touch_prob=0.0, overlap_prob=0.0, slip_prob=0.15,
                           lighting="mild", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=12),
    "stop_restart": dict(duration=30, speed=[(0, 160), (8, 160), (10, 0), (14, 0), (16, 200), (22, 200), (23.5, 0), (26, 0), (27, 140), (30, 140)],
                         gap=(60, 240), touch_prob=0.0, overlap_prob=0.0, slip_prob=0.1,
                         lighting="mild", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=13),
    "close_spacing": dict(duration=24, speed=[(0, 170), (24, 170)], gap=(8, 45),
                          touch_prob=0.0, overlap_prob=0.0, slip_prob=0.0,
                          lighting="mild", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=14),
    "touching_overlap": dict(duration=30, speed=[(0, 150), (30, 150)], gap=(40, 200),
                             touch_prob=0.35, overlap_prob=0.2, slip_prob=0.0,
                             lighting="mild", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=15),
    "colors_sizes": dict(duration=26, speed=[(0, 150), (26, 150)], gap=(50, 220),
                         touch_prob=0.0, overlap_prob=0.0, slip_prob=0.1,
                         lighting="mild", jitter=1.0, hard_colors=True, size_range=(0.55, 1.5), seed=16),
    "lighting": dict(duration=30, speed=[(0, 150), (30, 150)], gap=(50, 220),
                     touch_prob=0.1, overlap_prob=0.0, slip_prob=0.1,
                     lighting="strong", jitter=1.0, hard_colors=False, size_range=(0.8, 1.2), seed=17),
    # everything at once - the main demo video
    "full_demo": dict(duration=50, speed=[(0, 120), (6, 120), (9, 230), (15, 230), (17.5, 0), (21, 0), (23, 160),
                                          (31, 160), (34, 90), (40, 90), (43, 210), (50, 210)],
                      gap=(10, 220), touch_prob=0.2, overlap_prob=0.1, slip_prob=0.12,
                      lighting="strong", jitter=1.8, hard_colors=True, size_range=(0.6, 1.35), seed=42),
}

COLORS = {  # BGR
    "cardboard": (75, 135, 185), "red": (45, 45, 200), "blue": (190, 100, 35),
    "green": (70, 165, 60), "yellow": (40, 205, 225), "white": (228, 228, 225),
    "orange": (30, 125, 240), "purple": (150, 60, 125), "teal": (160, 160, 40),
}
HARD_COLORS = {"dark_grey": (42, 44, 46), "khaki": (95, 120, 125)}   # low contrast vs belt
BELT_BGR = (62, 66, 64)


# ============================================================================ sprites
def _shade(img: np.ndarray, alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a soft linear lighting gradient across the object."""
    h, w = alpha.shape
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (xx - w / 2) * math.cos(ang) + (yy - h / 2) * math.sin(ang)
    g = 1.0 + 0.18 * g / max(1.0, float(np.abs(g).max()))
    return np.clip(img.astype(np.float32) * g[..., None], 0, 255)


def _rotate(img: np.ndarray, alpha: np.ndarray, angle: float):
    h, w = alpha.shape
    diag = int(math.ceil(math.hypot(w, h))) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 2] += (diag - w) / 2
    M[1, 2] += (diag - h) / 2
    img_r = cv2.warpAffine(img, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    a_r = cv2.warpAffine(alpha, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    ys, xs = np.nonzero(a_r > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return img_r[y0:y1, x0:x1], a_r[y0:y1, x0:x1]


def make_sprite(rng: np.random.Generator, kind: str, color: tuple, scale: float):
    """Render one object top-down (1 px = 1 mm). Returns (bgr float32, alpha float32)."""
    c = np.array(color, np.float32)
    if kind == "box":
        w, h = int(rng.uniform(70, 150) * scale), int(rng.uniform(55, 110) * scale)
        w, h = max(w, 30), max(h, 26)
        img = np.zeros((h, w, 3), np.float32)
        img[:] = c
        alpha = np.ones((h, w), np.float32)
        img = _shade(img, alpha, rng)
        if color == COLORS["cardboard"]:  # packing tape along the long axis
            t = max(6, h // 7)
            img[h // 2 - t // 2: h // 2 + t // 2, :] = np.clip(c * 1.25 + 10, 0, 255)
        if rng.random() < 0.6:            # shipping label with a barcode
            lw, lh = int(w * 0.35), int(h * 0.35)
            lx, ly = int(rng.uniform(2, w - lw - 2)), int(rng.uniform(2, h - lh - 2))
            img[ly:ly + lh, lx:lx + lw] = (235, 235, 235)
            for k in range(lx + 3, lx + lw - 3, 3):
                if rng.random() < 0.5:
                    img[ly + 3: ly + lh - 3, k] = (30, 30, 30)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), tuple(float(v) for v in c * 0.55), 2)
        angle = rng.uniform(-30, 30)
    elif kind == "can":
        d = max(30, int(rng.uniform(55, 85) * scale))
        img = np.zeros((d, d, 3), np.float32)
        alpha = np.zeros((d, d), np.float32)
        cv2.circle(alpha, (d // 2, d // 2), d // 2 - 1, 1.0, -1, cv2.LINE_AA)
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        r = np.hypot(xx - d / 2, yy - d / 2) / (d / 2)
        img[:] = c
        img *= (1.05 - 0.25 * r ** 2)[..., None]
        cv2.circle(img, (d // 2, d // 2), int(d * 0.40), (185, 185, 190), max(2, d // 18), cv2.LINE_AA)  # rim
        cv2.circle(img, (int(d * 0.35), int(d * 0.33)), max(2, d // 10), (245, 245, 245), -1, cv2.LINE_AA)  # glint
        angle = 0.0
    elif kind == "pouch":
        a, b = int(rng.uniform(40, 70) * scale), int(rng.uniform(28, 50) * scale)
        a, b = max(a, 18), max(b, 14)
        img = np.zeros((2 * b + 4, 2 * a + 4, 3), np.float32)
        alpha = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(alpha, (a + 2, b + 2), (a, b), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        img[:] = c
        noise = cv2.GaussianBlur(rng.normal(0, 1, alpha.shape).astype(np.float32), (0, 0), 3)
        img *= (1 + 0.25 * noise / (np.abs(noise).max() + 1e-6))[..., None]  # wrinkles
        img = _shade(img, alpha, rng)
        angle = rng.uniform(0, 180)
    else:  # bottle lying down (capsule)
        L, W = int(rng.uniform(120, 175) * scale), int(rng.uniform(42, 58) * scale)
        L, W = max(L, 50), max(W, 20)
        img = np.zeros((W, L, 3), np.float32)
        alpha = np.zeros((W, L), np.float32)
        r = W // 2
        cv2.rectangle(alpha, (r, 0), (L - r, W - 1), 1.0, -1)
        cv2.circle(alpha, (r, r), r, 1.0, -1, cv2.LINE_AA)
        cv2.circle(alpha, (L - r, r), r, 1.0, -1, cv2.LINE_AA)
        img[:] = c
        yy = np.arange(W, dtype=np.float32)
        img *= (1.1 - 0.35 * ((yy - W / 2) / (W / 2)) ** 2)[:, None, None]   # cylinder shading
        img[:, L - max(8, L // 9):] = (40, 40, 40) if color != (42, 44, 46) else (200, 200, 200)  # cap
        img[int(W * 0.25):int(W * 0.35), r:L - r] = np.clip(c * 1.5 + 40, 0, 255)  # highlight
        angle = rng.uniform(-35, 35)
    img = np.clip(img, 0, 255).astype(np.float32) * alpha[..., None]
    if angle != 0.0:
        img, alpha = _rotate(img, alpha, angle)
    return img, alpha


@dataclass
class SimObject:
    oid: int
    kind: str
    color_name: str
    u: float                 # centre position on the belt (mm) when belt position = 0
    y: float                 # lateral centre (mm from far belt edge)
    slip: float              # 0 = rides with belt; 0.08 = 8 % slower than the belt
    z: int                   # draw order
    group: str               # "", "touching", "overlap"
    sprite: np.ndarray = field(repr=False, default=None)
    alpha: np.ndarray = field(repr=False, default=None)
    shadow: np.ndarray = field(repr=False, default=None)
    p_enter: float = 0.0     # belt position at which slipping starts

    @property
    def length(self) -> int:
        return self.alpha.shape[1]

    @property
    def height(self) -> int:
        return self.alpha.shape[0]

    def x_at(self, p: float) -> float:
        """Centre x (mm) for belt position p."""
        return self.u + p - self.slip * max(0.0, p - self.p_enter)


# ============================================================================ generator
class ConveyorSimulator:
    def __init__(self, cfg: dict, scenario: dict, seed: int):
        g = cfg["generator"]
        self.W_img, self.H_img, self.fps = int(g["width"]), int(g["height"]), float(g["fps"])
        self.L, self.BW = int(g["belt_length_mm"]), int(g["belt_width_mm"])
        self.rail, self.E = int(g["rail_mm"]), int(g["extension_mm"])
        self.sc = scenario
        self.rng = np.random.default_rng(seed)
        cv2.setRNGSeed(int(seed))          # cv2.randn (sensor noise) must be reproducible too
        self.canvas_w = self.L + 2 * self.E
        self.canvas_h = self.BW + 2 * self.rail

        quad = np.array(g["camera_quad"], np.float32)
        src = np.array([[self.E, self.rail], [self.E + self.L, self.rail],
                        [self.E + self.L, self.rail + self.BW], [self.E, self.rail + self.BW]], np.float32)
        self.Hcam = cv2.getPerspectiveTransform(src, quad)

        self.n_frames = int(round(scenario["duration"] * self.fps))
        self._build_speed_profile()
        self._build_textures()
        self._build_objects()
        self._build_lighting()

    # -------------------------------------------------------------- speed
    def _build_speed_profile(self):
        kp = np.array(self.sc["speed"], np.float64)
        t = np.arange(self.n_frames) / self.fps
        self.speed = np.interp(t, kp[:, 0], kp[:, 1])            # mm/s at each frame
        # belt position = integral of speed (position at frame i is reached at t_i)
        self.pos = np.concatenate([[0.0], np.cumsum(self.speed[1:] / self.fps)])

    # -------------------------------------------------------------- textures
    def _build_textures(self):
        rng = self.rng
        P = 3000  # belt texture period (mm)
        h = self.BW
        base = np.zeros((h, P), np.float32)
        base += cv2.GaussianBlur(rng.normal(0, 1, (h, P)).astype(np.float32), (0, 0), 1.2) * 9
        base += cv2.GaussianBlur(rng.normal(0, 1, (h, P)).astype(np.float32), (0, 0), 5) * 14
        tex = np.zeros((h, P, 3), np.float32)
        tex[:] = BELT_BGR
        tex += base[..., None]
        for _ in range(700):  # scuffs and dirt marks
            x, y = int(rng.uniform(0, P)), int(rng.uniform(0, h))
            ln, ang = rng.uniform(4, 22), rng.uniform(0, math.pi)
            x2, y2 = int(x + ln * math.cos(ang)), int(y + ln * math.sin(ang))
            v = float(rng.choice([-1, 1]) * rng.uniform(10, 24))
            cv2.line(tex, (x, y), (x2, y2), (v + 64, v + 66, v + 64), int(rng.integers(1, 3)), cv2.LINE_AA)
        for sx in range(150, P, 750):  # belt splices / seams
            tex[:, sx:sx + 5] += 16
            tex[:, sx + 5:sx + 7] -= 14
        self.P = P
        self.belt_tex = np.concatenate([tex, tex[:, : self.canvas_w + 4]], axis=1)

        rail = np.zeros((self.rail, self.canvas_w, 3), np.float32)
        rail[:] = (150, 152, 158)
        rail += cv2.GaussianBlur(rng.normal(0, 1, rail.shape[:2]).astype(np.float32), (0, 0), 2)[..., None] * 6
        rail[: self.rail // 5] *= 0.75
        for bx in range(30, self.canvas_w, 110):  # bolts = static features
            cv2.circle(rail, (bx, self.rail // 2), 6, (90, 90, 95), -1, cv2.LINE_AA)
            cv2.circle(rail, (bx - 2, self.rail // 2 - 2), 2, (210, 210, 215), -1, cv2.LINE_AA)
        self.rail_top = rail
        self.rail_bot = rail[::-1].copy()

        floor = np.zeros((self.H_img, self.W_img, 3), np.float32)
        yy = np.linspace(0, 1, self.H_img, dtype=np.float32)[:, None]
        floor[:] = (55, 58, 60)
        floor += (yy * 25)[..., None]
        floor += cv2.GaussianBlur(rng.normal(0, 1, (self.H_img, self.W_img)).astype(np.float32), (0, 0), 3)[..., None] * 6
        cv2.line(floor, (0, int(self.H_img * 0.93)), (self.W_img, int(self.H_img * 0.88)), (40, 170, 200), 10)  # safety line
        self.floor = floor

    # -------------------------------------------------------------- objects
    def _new_object(self, oid: int, u: float, y: float | None, group: str, slip: float) -> SimObject:
        rng = self.rng
        palette = dict(COLORS)
        if self.sc["hard_colors"] and rng.random() < 0.15:
            palette = HARD_COLORS
        cname = str(rng.choice(list(palette)))
        kind = str(rng.choice(["box", "box", "can", "pouch", "bottle"]))
        lo, hi = self.sc["size_range"]
        sprite, alpha = make_sprite(rng, kind, palette[cname], rng.uniform(lo, hi))
        o = SimObject(oid, kind, cname, u, 0.0, slip, int(rng.integers(0, 1000)), group, sprite, alpha)
        sh = cv2.GaussianBlur(np.pad(alpha, 12), (0, 0), 4.0)
        o.shadow = sh
        margin = 8
        lo_y, hi_y = margin + o.height / 2, self.BW - margin - o.height / 2
        o.y = float(np.clip(y if y is not None else rng.uniform(lo_y, hi_y), lo_y, hi_y))
        return o

    def _build_objects(self):
        rng, sc = self.rng, self.sc
        total_travel = float(self.pos[-1])
        objs: list[SimObject] = []
        cursor = self.L * 0.30        # first object already on the belt, upstream of the line
        oid = 0
        prev: SimObject | None = None
        while cursor > -(total_travel + self.E + 200):
            r = rng.random()
            group = ""
            if prev is not None and prev.group == "" and r < sc["touch_prob"]:
                group = "touching"
            elif prev is not None and prev.group == "" and r < sc["touch_prob"] + sc["overlap_prob"]:
                group = "overlap"
            slip = 0.0
            if group == "" and rng.random() < sc["slip_prob"]:
                slip = float(rng.uniform(0.05, 0.12))
            y = None
            if group and prev is not None:
                y = prev.y + rng.uniform(-0.35, 0.35) * prev.height
            o = self._new_object(oid, 0.0, y, group, slip)
            if prev is None:
                o.u = cursor
            else:
                if group == "touching":
                    gap = rng.uniform(-3, 0)
                elif group == "overlap":
                    gap = -rng.uniform(0.2, 0.35) * min(o.length, prev.length)
                else:
                    gap = rng.uniform(*sc["gap"])
                    if slip > 0 or prev.slip > 0:   # room so a slower object is not rear-ended
                        gap = max(gap, 260)
                o.u = prev.u - prev.length / 2 - gap - o.length / 2
                if group:
                    prev.group = group      # both members of a group carry the label
                    o.slip = prev.slip = 0.0
            # slipping starts when the object enters the camera view
            o.p_enter = -o.u - self.E
            objs.append(o)
            prev = o
            oid += 1
            cursor = o.u
        self.objects = objs

    # -------------------------------------------------------------- lighting
    def _build_lighting(self):
        rng, n = self.rng, self.n_frames
        t = np.arange(n) / self.fps
        if self.sc["lighting"] == "strong":
            D = t[-1] if n > 1 else 1.0
            kp_t = np.array([0, 0.25, 0.32, 0.5, 0.55, 0.72, 0.72001, 1.0]) * D
            kp_g = np.array([1.0, 1.0, 0.5, 0.5, 1.15, 1.15, 0.78, 0.78])
            g = np.interp(t, kp_t, kp_g)
            flick = 1 + 0.05 * np.sin(2 * math.pi * 3.1 * t) * (rng.random(n) < 0.4)
            self.ct = np.stack([np.interp(t, [0, D], [1.0, 0.86]), np.ones(n), np.interp(t, [0, D], [1.0, 1.1])], 1)
            self.band_t = (0.38 * D, 0.38 * D + 7.0)  # dark band crossing the scene
        else:
            g = 1 + 0.08 * np.sin(2 * math.pi * t / 10.0)
            flick = 1 + 0.015 * rng.standard_normal(n)
            self.ct = np.ones((n, 3))
            self.band_t = None
        self.gain = g * flick
        yy, xx = np.mgrid[0:self.H_img, 0:self.W_img].astype(np.float32)
        r2 = ((xx - self.W_img / 2) / self.W_img) ** 2 + ((yy - self.H_img / 2) / self.H_img) ** 2
        self.vignette = (1.0 - 0.9 * r2).astype(np.float32)
        self.xcol = np.arange(self.W_img, dtype=np.float32)
        # camera shake: smooth random walk
        j = np.zeros((n, 2))
        amp = float(self.sc["jitter"])
        for i in range(1, n):
            j[i] = 0.85 * j[i - 1] + rng.normal(0, 0.35 * amp, 2)
        self.jitter = np.clip(j, -2.5 * amp, 2.5 * amp)

    # -------------------------------------------------------------- render
    def _paste(self, canvas, img, alpha, cx, cy):
        h, w = alpha.shape
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
        if X1 <= X0 or Y1 <= Y0:
            return
        a = alpha[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
        canvas[Y0:Y1, X0:X1] = canvas[Y0:Y1, X0:X1] * (1 - a) + img[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]

    def render(self, i: int):
        p = float(self.pos[i])
        canvas = np.empty((self.canvas_h, self.canvas_w, 3), np.float32)
        canvas[: self.rail] = self.rail_top
        canvas[self.rail + self.BW:] = self.rail_bot
        # scrolling belt: column x shows texture index (x - p) mod P, sub-pixel via warpAffine
        p_int = math.floor(p)
        frac = p - p_int
        si = (-p_int) % self.P
        strip = self.belt_tex[:, si: si + self.canvas_w + 2]
        M = np.float32([[1, 0, frac], [0, 1, 0]])
        canvas[self.rail:self.rail + self.BW] = cv2.warpAffine(strip, M, (self.canvas_w, self.BW))[:, :]

        visible = []
        for o in self.objects:
            x = o.x_at(p)
            cx = x + self.E
            if -o.length < cx < self.canvas_w + o.length:
                visible.append((o, x))
        # shadows (only on the belt)
        sh = np.zeros((self.canvas_h, self.canvas_w), np.float32)
        for o, x in visible:
            s = o.shadow
            self._paste_alpha(sh, s, x + self.E + 7, o.y + self.rail + 9)
        belt = canvas[self.rail:self.rail + self.BW]
        belt *= (1 - 0.45 * np.clip(sh[self.rail:self.rail + self.BW], 0, 1))[..., None]
        for o, x in sorted(visible, key=lambda v: v[0].z):
            self._paste(canvas, o.sprite, o.alpha, x + self.E, o.y + self.rail)

        frame = cv2.warpPerspective(canvas, self.Hcam, (self.W_img, self.H_img), dst=self.floor.copy(),
                                    borderMode=cv2.BORDER_TRANSPARENT)
        # lighting: global gain x vignette x optional moving shadow band x colour temperature
        gain = self.vignette * float(self.gain[i])
        if self.band_t is not None:
            t = i / self.fps
            t0, t1 = self.band_t
            if t0 <= t <= t1:
                bx = -200 + (self.W_img + 400) * (t - t0) / (t1 - t0)
                band = 1 - 0.45 * np.exp(-((self.xcol - bx) / 110.0) ** 2)   # 1-D, broadcast over rows
                gain = gain * band[None, :]
        frame = cv2.multiply(frame, cv2.merge([(gain * float(c)).astype(frame.dtype) for c in self.ct[i]]))
        noise = np.empty_like(frame)
        cv2.randn(noise, 0.0, 3.5)
        frame += noise
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.7)
        jx, jy = self.jitter[i]
        if abs(jx) > 1e-3 or abs(jy) > 1e-3:
            frame = cv2.warpAffine(frame, np.float32([[1, 0, jx], [0, 1, jy]]), (self.W_img, self.H_img),
                                   borderMode=cv2.BORDER_REFLECT)
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(1_796_886_000 + i / self.fps))
        cv2.putText(frame, f"CAM-03  {ts}", (self.W_img - 330, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        return frame, p, visible

    @staticmethod
    def _paste_alpha(dst, a, cx, cy):
        h, w = a.shape
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(dst.shape[1], x0 + w), min(dst.shape[0], y0 + h)
        if X1 > X0 and Y1 > Y0:
            np.maximum(dst[Y0:Y1, X0:X1], a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], out=dst[Y0:Y1, X0:X1])

    def gt_frame(self, i: int, p: float, visible) -> dict:
        v_belt = float(self.speed[i])
        objs = []
        for o, x in visible:
            if not (-o.length / 2 <= x <= self.L + o.length / 2):
                continue  # centre clearly outside the calibrated section
            v = v_belt * (1 - o.slip) if p >= o.p_enter else v_belt
            cx_canvas, cy_canvas = x + self.E, o.y + self.rail
            img_pt = cv2.perspectiveTransform(np.float32([[[cx_canvas, cy_canvas]]]), self.Hcam)[0, 0]
            img_pt = img_pt + self.jitter[i]
            objs.append(dict(id=o.oid, x_mm=round(x, 2), y_mm=round(o.y, 2), speed_mm_s=round(v, 2),
                             img_x=round(float(img_pt[0]), 1), img_y=round(float(img_pt[1]), 1),
                             inside_roi=bool(0 <= x <= self.L)))
        return dict(frame=i, t=round(i / self.fps, 4), belt_speed_mm_s=round(v_belt, 3),
                    belt_pos_mm=round(p, 3), status="STOPPED" if v_belt < 1.0 else "RUNNING",
                    light_gain=round(float(self.gain[i]), 3),
                    jitter_px=[round(float(v), 2) for v in self.jitter[i]], objects=objs)


def generate(cfg: dict, name: str, out_path: Path | None = None, seed: int | None = None) -> tuple[Path, Path]:
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Choose from: {', '.join(SCENARIOS)}")
    sc = SCENARIOS[name]
    seed = sc["seed"] if seed is None else seed
    sim = ConveyorSimulator(cfg, sc, seed)
    out_path = Path(out_path) if out_path else PROJECT_DIR / "samples" / f"{name}.mp4"
    ensure_dir(out_path.parent)
    gt_path = out_path.with_name(out_path.stem + "_gt.json")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), sim.fps, (sim.W_img, sim.H_img))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {out_path}")
    frames_gt = []
    t0 = time.perf_counter()
    for i in range(sim.n_frames):
        frame, p, visible = sim.render(i)
        writer.write(frame)
        frames_gt.append(sim.gt_frame(i, p, visible))
        if i == sim.n_frames // 3:
            cv2.imwrite(str(out_path.with_name(out_path.stem + "_preview.jpg")), frame)
    writer.release()
    g = cfg["generator"]
    meta = dict(scenario=name, seed=seed, fps=sim.fps, n_frames=sim.n_frames, width=sim.W_img, height=sim.H_img,
                belt_length_mm=sim.L, belt_width_mm=sim.BW, camera_quad=g["camera_quad"],
                speed_keypoints=sc["speed"], lighting=sc["lighting"],
                objects=[dict(id=o.oid, kind=o.kind, color=o.color_name, length_mm=o.length, width_mm=o.height,
                              y_mm=round(o.y, 1), slip=round(o.slip, 3), group=o.group) for o in sim.objects],
                note="x_mm: along the belt from the upstream calibration edge; y_mm: across the belt from the far edge.")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(dict(meta=meta, frames=frames_gt), f)
    print(f"[generator] {name}: {sim.n_frames} frames, {len(sim.objects)} objects scheduled -> {out_path.name} "
          f"({time.perf_counter() - t0:.1f}s)")
    return out_path, gt_path


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic CCTV conveyor videos with ground truth.")
    ap.add_argument("--scenario", default="full_demo", help=f"one of: {', '.join(SCENARIOS)}")
    ap.add_argument("--all", action="store_true", help="generate every scenario")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="output .mp4 path (single scenario only)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = list(SCENARIOS) if args.all else [args.scenario]
    for n in names:
        generate(cfg, n, Path(args.out) if (args.out and not args.all) else None, args.seed)


if __name__ == "__main__":
    main()
