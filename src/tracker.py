"""
Multi-object tracking + line-crossing counting.

Tracker = centroid tracker with motion prediction
    Plain centroid trackers match each detection to the NEAREST previous
    centroid. That breaks when objects move further per frame than they are
    apart (fast belt, closely spaced objects).
    Improvement used here: objects ride on the belt, so each track is first
    PREDICTED forward by the belt displacement measured this frame (optical
    flow) plus the track's own learned slip (residual), and detections are
    matched to the predictions.

Association: greedy nearest-pair assignment within a gate (distance limit).
    Greedy is O(N*M log) and for a handful of objects equivalent in practice to
    the Hungarian algorithm, without the scipy dependency.

Robustness
    * new tracks are TENTATIVE until seen `min_hits` times (noise blobs die).
    * a track without a detection COASTS on its prediction for up to
      `max_coast_frames` frames (detection dropout, two objects briefly merged
      into one blob). While the belt is STOPPED the miss counter is frozen -
      a stopped object cannot leave.
    * counting uses a per-track `counted` flag -> an object is counted once,
      even if its centroid jitters around the line.
    * a track born downstream of the line can never be counted (no crossing),
      which prevents double counting after a track is lost and re-created.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from calibration import Geometry
from detector import Detection
from speed_estimator import ObjectSpeedEstimator


@dataclass
class Track:
    tid: int
    cx: float
    cy: float
    det: Detection
    speed_est: ObjectSpeedEstimator
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    counted: bool = False
    crossed: bool = False
    ref_mode: str = ""
    eligible: bool = True          # False if the track was born downstream of the line
    coasting: bool = False
    first_t: float = 0.0
    last_seen_t: float = 0.0
    residual: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    trail: list = field(default_factory=list)

    @property
    def speed(self):
        return self.speed_est.speed


@dataclass
class CountEvent:
    t: float
    frame: int
    tid: int
    cx: float
    cy: float


class CentroidTracker:
    def __init__(self, cfg: dict, geom: Geometry):
        c = cfg.get("tracking", {}) or {}
        self.cfg = cfg
        self.geom = geom
        self.gate = geom.mm_to_px(c.get("gate_mm", 45))
        self.min_hits = int(c.get("min_hits", 3))
        self.max_coast = int(c.get("max_coast_frames", 15))
        self.max_lost_s = float(c.get("max_lost_s", 20.0))
        self.res_alpha = float(c.get("residual_alpha", 0.3))
        self.max_slip = float(c.get("max_slip_fraction", 0.3))
        self.s_line, self.line_pts = geom.count_line_view(float(c.get("count_line_fraction", 0.55)))
        self.tracks: list[Track] = []
        self.next_id = 1
        self.total = 0
        self.events: list[CountEvent] = []

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _add_speed_sample(tr: "Track", d: Detection, t: float, cam_offset: np.ndarray) -> None:
        """Feed the speed estimator with the detection's reference point (camera-shake corrected).
        When the reference point changes (centroid <-> visible edge) the old samples are not
        comparable any more -> restart the line fit (the smoothed speed is kept)."""
        if d.ref_mode == "none":
            return
        if d.ref_mode != tr.ref_mode:
            tr.speed_est.reset_history()
            tr.ref_mode = d.ref_mode
        tr.speed_est.add(t, d.ref_x - cam_offset[0], d.ref_y - cam_offset[1])

    # ------------------------------------------------------------------ update
    def update(self, dets: list[Detection], belt_disp: np.ndarray, cam_offset: np.ndarray,
               belt_moving: bool, t: float, frame_idx: int) -> list[CountEvent]:
        geom = self.geom
        # 1) predict every track: belt motion + the track's own slip
        preds = np.array([[tr.cx, tr.cy] for tr in self.tracks], np.float32).reshape(-1, 2)
        if len(self.tracks):
            preds = preds + belt_disp[None, :] + np.array([tr.residual for tr in self.tracks], np.float32)

        # 2) greedy assignment: take the globally closest (track, detection) pair first
        matches, used_t, used_d = [], set(), set()
        if len(self.tracks) and len(dets):
            dc = np.array([[d.cx, d.cy] for d in dets], np.float32)
            cost = np.linalg.norm(preds[:, None, :] - dc[None, :, :], axis=2)
            # large objects get a proportionally larger gate (their centroid moves more on merges/splits)
            gates = np.array([max(self.gate, 0.35 * max(d.bbox[2], d.bbox[3])) for d in dets], np.float32)
            for flat in np.argsort(cost, axis=None):
                ti, di = np.unravel_index(flat, cost.shape)
                if cost[ti, di] > gates[di]:
                    continue
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                matches.append((ti, di))

        events: list[CountEvent] = []
        s_prev = {tr.tid: geom.along(tr.cx, tr.cy) for tr in self.tracks}
        # previous footprint of each track, moved to where we predict it is now
        prev_contours = {tr.tid: (tr.det.contour + (preds[i] - [tr.cx, tr.cy])).astype(np.float32).reshape(-1, 1, 2)
                         for i, tr in enumerate(self.tracks)}

        # 3) matched tracks
        for ti, di in matches:
            tr, d = self.tracks[ti], dets[di]
            actual = np.array([d.cx - tr.cx, d.cy - tr.cy], np.float32)
            if not d.split and not tr.coasting:
                tr.residual = (1 - self.res_alpha) * tr.residual + self.res_alpha * (actual - belt_disp)
                # physical limit: an object can slip only a fraction of the belt motion
                lim = self.max_slip * float(np.linalg.norm(belt_disp)) + 0.3
                nrm = float(np.linalg.norm(tr.residual))
                if nrm > lim:
                    tr.residual *= lim / nrm
            tr.cx, tr.cy, tr.det = d.cx, d.cy, d
            tr.hits += 1
            tr.misses = 0
            tr.coasting = False
            tr.last_seen_t = t
            if tr.hits >= self.min_hits:
                tr.confirmed = True
            self._add_speed_sample(tr, d, t, cam_offset)

        # 4) unmatched tracks coast on their prediction
        for ti, tr in enumerate(self.tracks):
            if ti in used_t:
                continue
            tr.cx, tr.cy = float(preds[ti, 0]), float(preds[ti, 1])
            tr.coasting = True
            if belt_moving:
                tr.misses += 1

        # 5) counting (line crossing in the along-belt coordinate)
        for tr in self.tracks:
            s_now = geom.along(tr.cx, tr.cy)
            if s_prev[tr.tid] < self.s_line <= s_now:
                tr.crossed = True
            # count only while the object is actually DETECTED: a coasting track that crossed
            # on prediction alone is counted when it is re-detected (crossed flag persists)
            if tr.crossed and tr.confirmed and tr.eligible and not tr.counted and not tr.coasting:
                tr.counted = True
                self.total += 1
                ev = CountEvent(t, frame_idx, tr.tid, tr.cx, tr.cy)
                events.append(ev)
                self.events.append(ev)

        # 6) delete dead tracks
        alive = []
        for tr in self.tracks:
            s = geom.along(tr.cx, tr.cy)
            gone = s > geom.s_max + self.gate or s < geom.s_min - 4 * self.gate
            too_long = tr.misses > (self.max_coast if tr.confirmed else 2)
            if gone or too_long or (t - tr.last_seen_t) > self.max_lost_s:
                continue
            tr.trail.append((tr.cx, tr.cy))
            if len(tr.trail) > 30:
                tr.trail.pop(0)
            alive.append(tr)
        self.tracks = alive

        # 7) new tracks for unmatched detections
        #    A detection whose centroid lies inside the (belt-shifted) footprint an existing
        #    track had in the previous frame is a FRAGMENT of an object we already track
        #    (unstable split, glare) -> no new track. If a split is real and persistent, the
        #    old track shrinks to one part and the other part is born one frame later.
        footprints = [(tr, prev_contours[tr.tid]) for tr in self.tracks if tr.tid in prev_contours]
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            if any(cv2.pointPolygonTest(cnt, (float(d.cx), float(d.cy)), False) >= 0 for _, cnt in footprints):
                continue
            tr = Track(self.next_id, d.cx, d.cy, d,
                       ObjectSpeedEstimator(self.cfg, geom.units_per_px, geom.direction),
                       first_t=t, last_seen_t=t)
            # a track born on/after the line must never count (prevents double counts)
            if geom.along(d.cx, d.cy) >= self.s_line:
                tr.eligible = False
            self.next_id += 1
            self._add_speed_sample(tr, d, t, cam_offset)
            self.tracks.append(tr)
        return events
