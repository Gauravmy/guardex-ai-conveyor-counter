"""
Object detection on the conveyor - classical CV, no neural network.

Why not background subtraction?
    The belt surface itself moves (so MOG2 marks it as foreground) and when the
    belt STOPS the objects stop too and are absorbed into the background model.
    Objects riding on a belt are better found by APPEARANCE: "what does not look
    like belt material".

Steps (all O(number of pixels), CPU friendly)
    1. IlluminationNormalizer: estimate a smooth lighting field from robust
       row/column medians of the belt and divide it out -> belt has the same
       brightness everywhere and at all times (lighting drift, flicker,
       moving shadow bands, vignetting).
    2. Belt model: median Lab colour of the ROI (belt dominates the ROI).
    3. Per-pixel distance to the belt colour. Being DARKER than the belt is
       down-weighted (cast shadows are darker but have the belt's chroma),
       colour (a*, b*) is up-weighted.
    4. Adaptive threshold = max(min_threshold, k * robust sigma) where sigma is
       estimated from the median absolute deviation (MAD) of the distance.
    5. Morphological open (specks, seams) + close (glare/labels), hole filling.
    6. Connected components + area filter.
    7. Touching / overlapping objects: distance transform -> local maxima as
       markers -> watershed. Two parts are only kept separate if there is a
       real "neck" between them OR their colours clearly differ.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from calibration import Geometry
from utils import odd


@dataclass
class Detection:
    cx: float                      # centroid in processing-view px
    cy: float
    bbox: tuple[int, int, int, int]
    area: float                    # px^2
    contour: np.ndarray            # Nx2 int32 (view px)
    partial: bool                  # touches the entry/exit zone -> centroid biased
    split: bool = False            # produced by the splitter
    ref_mode: str = "centroid"     # point used for speed: centroid | lead (entering) | trail (leaving) | none
    ref_x: float = 0.0
    ref_y: float = 0.0


# ============================================================================ illumination
class IlluminationNormalizer:
    """Divide out a smooth 2-D illumination field estimated from BELT pixels only.

    * The view is divided into blocks (~20x20 mm). For every block the mean
      brightness of belt pixels is computed; pixels covered by objects in the
      previous frame are excluded (they would bias the estimate).
      Implemented with two INTER_AREA resizes -> well below 1 ms.
    * Blocks mostly covered by objects are filled from neighbouring belt blocks
      (normalised convolution at two scales). The field is recomputed from
      scratch every frame - no temporal memory, so a wrong estimate can never
      "stick" (an earlier version with a temporal hold left ghost blobs behind).
    * image = image * target / field.
    Handles global dimming, flicker, vignetting and shadow bands in any direction.
    """

    def __init__(self, cfg: dict, geom: Geometry):
        c = cfg.get("illumination", {}) or {}
        self.enabled = bool(c.get("enabled", True))
        self.target = float(c.get("target_level", 110))
        self.block = max(4, int(round(geom.mm_to_px(float(c.get("block_mm", 20))))))
        self.min_cov = float(c.get("min_coverage", 0.35))
        self.sigma = float(c.get("smooth_blocks", 1.2))
        self.roi01 = (geom.roi_mask > 0).astype(np.float32)
        h, w = geom.roi_mask.shape
        self.nb = (max(1, int(np.ceil(w / self.block))), max(1, int(np.ceil(h / self.block))))
        self.last_gain = 1.0

    def _fill(self, val, w, sigma):
        num = cv2.GaussianBlur(val * w, (0, 0), sigma)
        den = cv2.GaussianBlur(w, (0, 0), sigma)
        return num, den

    def __call__(self, bgr: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
        if not self.enabled:
            return bgr
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = self.roi01 if exclude is None else self.roi01 * (exclude == 0)
        s = cv2.resize(gray * m, self.nb, interpolation=cv2.INTER_AREA)
        c = cv2.resize(m, self.nb, interpolation=cv2.INTER_AREA)
        valid = c >= self.min_cov
        if not valid.any():
            return bgr
        val = s / np.maximum(c, 1e-6)
        g = float(np.median(val[valid]))
        if g < 1:
            return bgr
        if exclude is None:
            # first frame: no object mask yet -> reject blocks far from the median (objects)
            valid &= np.abs(val - g) < 0.25 * g
        w = valid.astype(np.float32)
        num, den = self._fill(val, w, self.sigma)
        num2, den2 = self._fill(val, w, 4 * self.sigma)        # coarse fill under large objects
        fine = num / np.maximum(den, 1e-6)
        coarse = np.where(den2 > 1e-3, num2 / np.maximum(den2, 1e-6), g)
        a = np.clip(den / 0.3, 0, 1)                           # blend: fine where there is support
        sm = (a * fine + (1 - a) * coarse).astype(np.float32)
        illum = cv2.resize(sm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        gain = self.target / np.maximum(illum, 4.0)
        self.last_gain = self.target / g
        return cv2.convertScaleAbs(cv2.multiply(bgr.astype(np.float32), cv2.merge([gain, gain, gain])))


# ============================================================================ detector
class ObjectDetector:
    def __init__(self, cfg: dict, geom: Geometry):
        d = cfg.get("detection", {}) or {}
        self.geom = geom
        self.blur = odd(d.get("blur_ksize", 5))
        self.w_dark = float(d.get("dark_weight", 0.45))
        self.w_bright = float(d.get("bright_weight", 1.0))
        self.w_chroma = float(d.get("chroma_weight", 1.6))
        self.k = float(d.get("threshold_k", 6.0))
        self.min_thr = float(d.get("min_threshold", 16.0))
        self.open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(geom.mm_to_px(d.get("open_kernel_mm", 10)), 3),) * 2)
        self.close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(geom.mm_to_px(d.get("close_kernel_mm", 12)), 3),) * 2)
        self.min_area = geom.mm2_to_px2(d.get("min_area_mm2", 1000))
        self.max_area = geom.mm2_to_px2(d.get("max_area_mm2", 150000))
        self.edge_px = geom.mm_to_px(d.get("edge_zone_mm", 20))
        self.edge_zone = geom.edge_zone_mask(self.edge_px)
        s = d.get("split", {}) or {}
        self.split_enabled = bool(s.get("enabled", True))
        self.split_method = str(s.get("method", "convexity"))
        self.defect_min_px = geom.mm_to_px(s.get("min_defect_depth_mm", 8))
        self.defect_rel = float(s.get("min_defect_depth_rel", 0.12))
        self.max_cut_rel = float(s.get("max_cut_rel", 1.6))
        self.split_min_area = geom.mm2_to_px2(s.get("min_blob_area_mm2", 4000))
        self.peak_win = odd(geom.mm_to_px(s.get("peak_window_mm", 30)), 3)
        self.min_peak_r = geom.mm_to_px(s.get("min_peak_radius_mm", 12))
        self.neck_ratio = float(s.get("neck_ratio", 0.72))
        self.color_diff = float(s.get("color_diff", 28.0))
        self.weak_neck_ratio = float(s.get("weak_neck_ratio", 0.9))
        self.roi = geom.roi_mask
        self.roi_idx = np.nonzero(self.roi[::2, ::2])   # subsampled ROI pixels for statistics
        self.normalizer = IlluminationNormalizer(cfg, geom)
        self.excl_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(geom.mm_to_px(20), 3),) * 2)
        # debug products of the last frame
        self.last_distance = None
        self.last_threshold = 0.0
        self.last_mask = None

    # ------------------------------------------------------------------ main
    def detect(self, view_bgr: np.ndarray) -> tuple[list[Detection], np.ndarray, np.ndarray]:
        """Returns (detections, foreground mask, illumination-normalised view)."""
        excl = None
        if self.last_mask is not None:   # objects of the previous frame must not bias the lighting estimate
            excl = cv2.dilate(self.last_mask, self.excl_k)
        norm = self.normalizer(view_bgr, excl)
        smooth = cv2.GaussianBlur(norm, (self.blur, self.blur), 0)
        lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

        # robust belt model (median over ROI, subsampled for speed)
        sub = lab[::2, ::2][self.roi_idx]
        ref = np.median(sub, axis=0)
        dL = lab[..., 0] - ref[0]
        wL = np.where(dL < 0, self.w_dark, self.w_bright).astype(np.float32)
        da = lab[..., 1] - ref[1]
        db = lab[..., 2] - ref[2]
        dist = cv2.sqrt((wL * dL) ** 2 + (self.w_chroma ** 2) * (da * da + db * db))

        dsub = dist[::2, ::2][self.roi_idx]
        med = float(np.median(dsub))
        mad = float(np.median(np.abs(dsub - med)))
        thr = max(self.min_thr, med + self.k * 1.4826 * mad)
        self.last_distance, self.last_threshold = dist, thr

        fg = ((dist > thr) & (self.roi > 0)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.open_k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.close_k)
        fg = self._fill_holes(fg)
        fg &= self.roi
        self.last_mask = fg

        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        dets: list[Detection] = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_area:
                continue
            x, y, w, h = stats[i, :4]
            comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
            parts = [comp]
            if self.split_enabled and area >= self.split_min_area:
                if self.split_method == "watershed":
                    parts = self._split_watershed(comp, lab[y:y + h, x:x + w])
                else:
                    parts = self._split_convexity(comp)
            for part in parts:
                d = self._make_detection(part, x, y, split=len(parts) > 1)
                if d is not None and self.min_area <= d.area <= self.max_area:
                    dets.append(d)
        return dets, fg, norm

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fill_holes(mask: np.ndarray) -> np.ndarray:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mask)
        cv2.drawContours(out, cnts, -1, 255, -1)
        return out

    def _make_detection(self, part: np.ndarray, ox: int, oy: int, split: bool) -> Detection | None:
        m = cv2.moments(part, binaryImage=True)
        if m["m00"] <= 0:
            return None
        cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2) + np.array([ox, oy])
        bx, by, bw, bh = cv2.boundingRect(cnt.astype(np.int32))
        ez = self.edge_zone[oy:oy + part.shape[0], ox:ox + part.shape[1]]
        partial = bool(np.any((part > 0) & (ez > 0)))
        cx, cy = m["m10"] / m["m00"] + ox, m["m01"] / m["m00"] + oy
        # Reference point for speed. A partly visible object's centroid moves even when the
        # object does not, but the edge that is fully visible is reliable:
        #   entering (touches upstream end)   -> leading (downstream) edge
        #   leaving  (touches downstream end) -> trailing (upstream) edge
        mode, rx, ry = "centroid", cx, cy
        if partial:
            g = self.geom
            s = cnt[:, 0] * g.direction[0] + cnt[:, 1] * g.direction[1]
            s_c = cx * g.direction[0] + cy * g.direction[1]
            at_entry = s.min() <= g.s_min + self.edge_px
            at_exit = s.max() >= g.s_max - self.edge_px
            if at_entry and not at_exit:
                mode, shift = "lead", s.max() - s_c
            elif at_exit and not at_entry:
                mode, shift = "trail", s.min() - s_c
            else:
                mode, shift = "none", 0.0
            rx, ry = cx + shift * g.direction[0], cy + shift * g.direction[1]
        return Detection(cx=cx, cy=cy, bbox=(bx, by, bw, bh), area=float(m["m00"]), contour=cnt.astype(np.int32),
                         partial=partial, split=split, ref_mode=mode, ref_x=float(rx), ref_y=float(ry))

    def _split_watershed(self, comp: np.ndarray, lab_crop: np.ndarray) -> list[np.ndarray]:
        """Split a blob into objects with marker-controlled watershed.

        markers  = plateaus of local maxima of the distance transform
                   (the "centres" of thick parts of the blob)
        decision = merge two neighbouring parts back unless
                   (a) the neck between them is clearly narrower than the
                       smaller part (saddle < neck_ratio * peak), or
                   (b) their mean colours differ (two different products).
        """
        pad = 2
        comp = cv2.copyMakeBorder(comp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        lab_crop = cv2.copyMakeBorder(lab_crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.peak_win, self.peak_win)))
        peaks = ((dist >= dil - 0.75) & (dist >= self.min_peak_r)).astype(np.uint8)
        n, markers = cv2.connectedComponents(peaks, connectivity=8)
        unpad = lambda m: m[pad:-pad, pad:-pad]
        if n - 1 < 2:
            return [unpad(comp)]

        # watershed on the inverted distance map: boundaries form at the necks
        landscape = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        landscape = cv2.merge([landscape] * 3)
        ws = markers.astype(np.int32) + 1          # 1 = background, 2.. = parts
        ws[(comp > 0) & (peaks == 0)] = 0          # unknown region to be flooded
        ws = cv2.watershed(landscape, ws)

        regions = {l: (ws == l) for l in range(2, n + 1)}
        regions = {l: r for l, r in regions.items() if r.any()}
        if len(regions) < 2:
            return [unpad(comp)]
        peak_val = {l: float(dist[r].max()) for l, r in regions.items()}
        mean_col = {l: lab_crop[r].mean(axis=0) for l, r in regions.items()}
        area = {l: int(r.sum()) for l, r in regions.items()}

        # union-find: merge neighbouring parts unless there is evidence of two objects
        parent = {l: l for l in regions}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        k3 = np.ones((3, 3), np.uint8)
        dil_r = {l: cv2.dilate(r.astype(np.uint8), k3, iterations=2) > 0 for l, r in regions.items()}
        keys = list(regions)
        edges = []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                touch = dil_r[a] & dil_r[b] & (comp > 0)
                if touch.any():
                    edges.append((float(dist[touch].max()), a, b))
        # merge strongest connections first; a group's peak is the max of its members,
        # so a small "junction" peak cannot chain two real objects together
        gpeak = dict(peak_val)
        gcol = dict(mean_col)
        garea = dict(area)
        for saddle, a, b in sorted(edges, reverse=True):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            ratio = saddle / max(1e-6, min(gpeak[ra], gpeak[rb]))
            color_d = float(np.linalg.norm(gcol[ra] - gcol[rb]))
            tiny = min(garea[ra], garea[rb]) < self.min_area
            # (a) clear neck -> two objects; (b) weaker neck + clearly different colour.
            # Colour alone is NOT enough: a label / tape on one box would split it.
            separate = ratio < self.neck_ratio or (ratio < self.weak_neck_ratio and color_d >= self.color_diff)
            if tiny or not separate:
                parent[ra] = rb
                tot = garea[ra] + garea[rb]
                gcol[rb] = (gcol[ra] * garea[ra] + gcol[rb] * garea[rb]) / tot
                gpeak[rb] = max(gpeak[ra], gpeak[rb])
                garea[rb] = tot

        groups: dict[int, np.ndarray] = {}
        for l, r in regions.items():
            root = find(l)
            groups[root] = groups.get(root, np.zeros_like(r)) | r
        if len(groups) < 2:
            return [unpad(comp)]
        # watershed boundary pixels (-1) are lost; give them back by a 1-px dilation inside the blob
        out = []
        for g in groups.values():
            m = cv2.dilate(g.astype(np.uint8) * 255, k3) & comp
            out.append(unpad(m))
        return out

    def _split_convexity(self, comp: np.ndarray) -> list[np.ndarray]:
        """Split a blob by cutting between its concavities (convexity defects).

        Two touching / overlapping convex objects form a NON-convex blob with
        concave "pinch points" where they meet. We cut along the shortest line
        between the two deepest pinch points, then repeat on each part
        (handles chains of 3+ objects). Labels or tape inside a box do not
        change its outline, so they never trigger a split.
        Limitation: two identical boxes touching flush end-to-end form a
        perfect rectangle - no concavity, no split.
        """
        out, queue = [], [comp]
        guard = 0
        while queue and guard < 8:
            guard += 1
            m = queue.pop()
            area = int(cv2.countNonZero(m))
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if area < 2 * self.min_area or not cnts:
                out.append(m)
                continue
            cnt = max(cnts, key=cv2.contourArea)
            cut = self._best_cut(cnt, area)
            if cut is None:
                out.append(m)
                continue
            cm = m.copy()
            cv2.line(cm, cut[0], cut[1], 0, 2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(cm, connectivity=4)
            parts = [(lab == i).astype(np.uint8) * 255 for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= self.min_area]
            if len(parts) < 2:
                out.append(m)
                continue
            queue.extend(parts)
        out.extend(queue)
        return out

    def _best_cut(self, cnt: np.ndarray, area: int):
        if len(cnt) < 10:
            return None
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is None or len(hull) < 4:
            return None
        try:
            defects = cv2.convexityDefects(cnt, np.sort(hull, axis=0))
        except cv2.error:
            return None
        if defects is None:
            return None
        pts = cnt.reshape(-1, 2)
        r = np.sqrt(area / np.pi)                        # equivalent radius of the blob
        min_depth = max(self.defect_min_px, self.defect_rel * r)
        deep = [(int(f), d / 256.0) for _, _, f, d in defects.reshape(-1, 4) if d / 256.0 >= min_depth]
        if not deep:
            return None
        best, best_score = None, 0.0
        n = len(pts)
        if len(deep) >= 2:
            for i in range(len(deep)):
                for j in range(i + 1, len(deep)):
                    (fi, di), (fj, dj) = deep[i], deep[j]
                    L = float(np.linalg.norm(pts[fi] - pts[fj]))
                    if L < 2 or L > self.max_cut_rel * r:
                        continue
                    score = (di + dj) / L
                    if score > best_score:
                        best, best_score = (tuple(int(v) for v in pts[fi]), tuple(int(v) for v in pts[fj])), score
        if best is None:
            # one strong pinch point only: cut to the closest contour point on the "other side"
            fi, di = max(deep, key=lambda v: v[1])
            if di < 1.5 * min_depth:
                return None
            idx = np.arange(n)
            far = np.minimum(np.abs(idx - fi), n - np.abs(idx - fi)) > n // 6
            if not far.any():
                return None
            dd = np.linalg.norm(pts[far] - pts[fi], axis=1)
            k = int(np.argmin(dd))
            if dd[k] > self.max_cut_rel * r:
                return None
            best = (tuple(int(v) for v in pts[fi]), tuple(int(v) for v in pts[far][k]))
        return best
