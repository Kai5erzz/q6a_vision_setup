"""SORT-inspired multi-object tracker (numpy-only, no scipy).

Lightweight tracker for stabilizing detection outputs across frames.
Uses greedy IoU matching (not Hungarian) for speed, and a simple
constant-velocity Kalman filter for position smoothing.

Designed for single-target gimbal control: maintains stable target_x/target_y
even when individual detections jitter or briefly disappear.

Usage:
    tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.3)
    tracks = tracker.update(detections)  # detections: list of (x1,y1,x2,y2,score,class_id)
    best = tracker.best_track()
"""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class TrackState:
    """State of a single tracked object."""
    track_id: int = 0
    bbox: np.ndarray = field(default_factory=lambda: np.zeros(4))  # x1,y1,x2,y2
    score: float = 0.0
    class_id: int = -1
    hits: int = 0
    age: int = 0
    time_since_update: int = 0
    # Kalman state: [cx, cy, w, h, vx, vy, vw, vh]
    state: np.ndarray = field(default_factory=lambda: np.zeros(8))
    # Smoothed position (EMA output)
    smooth_cx: float = 0.0
    smooth_cy: float = 0.0
    smooth_w: float = 0.0
    smooth_h: float = 0.0


class Track:
    """Public interface for a tracked object."""

    def __init__(self, state: TrackState):
        self._state = state

    @property
    def track_id(self) -> int:
        return self._state.track_id

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = self._state.bbox
        return (float(x1), float(y1), float(x2), float(y2))

    @property
    def center(self) -> Tuple[float, float]:
        return (self._state.smooth_cx, self._state.smooth_cy)

    @property
    def smooth_center(self) -> Tuple[float, float]:
        """EMA-smoothed center — the primary output for gimbal control."""
        return (self._state.smooth_cx, self._state.smooth_cy)

    @property
    def score(self) -> float:
        return self._state.score

    @property
    def class_id(self) -> int:
        return self._state.class_id

    @property
    def hits(self) -> int:
        return self._state.hits

    @property
    def age(self) -> int:
        return self._state.age

    @property
    def is_confirmed(self) -> bool:
        return self._state.hits >= 1 and self._state.time_since_update == 0


class SortTracker:
    """SORT-inspired tracker with greedy IoU matching and simple Kalman filter.

    Args:
        max_age: Max frames a track can go unmatched before deletion.
        min_hits: Min detections before a track is considered confirmed.
        iou_threshold: Minimum IoU for matching a detection to a track.
        ema_alpha: Smoothing factor for position EMA (lower = smoother).
    """

    def __init__(self, max_age: int = 5, min_hits: int = 1,
                 iou_threshold: float = 0.3, ema_alpha: float = 0.4):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.ema_alpha = ema_alpha
        self._tracks: List[TrackState] = []
        self._next_id = 1
        self._frame_count = 0

    def update(self, detections: List[Tuple]) -> List[Track]:
        """Update tracker with new detections.

        Args:
            detections: list of (x1, y1, x2, y2, score, class_id) tuples.
                        class_id is optional (default -1).

        Returns:
            list of Track objects for currently active tracks.
        """
        self._frame_count += 1

        # Parse detections into arrays
        if detections:
            dets = np.array([[d[0], d[1], d[2], d[3], d[4],
                              d[5] if len(d) > 5 else -1]
                             for d in detections], dtype=np.float32)
        else:
            dets = np.empty((0, 6), dtype=np.float32)

        # Predict existing tracks (constant velocity)
        for track in self._tracks:
            track.age += 1
            track.time_since_update += 1
            # Simple prediction: extrapolate velocity
            cx, cy, w, h, vx, vy = track.state[:6]
            track.state[0] = cx + vx
            track.state[1] = cy + vy
            # Update bbox from predicted state
            track.bbox = np.array([
                track.state[0] - track.state[2] / 2,
                track.state[1] - track.state[3] / 2,
                track.state[0] + track.state[2] / 2,
                track.state[1] + track.state[3] / 2,
            ])

        # Match detections to tracks using greedy IoU
        matched, unmatched_dets, unmatched_trks = self._match(dets)

        # Update matched tracks
        for d_idx, t_idx in matched:
            det = dets[d_idx]
            track = self._tracks[t_idx]
            self._update_track(track, det)

        # Create new tracks for unmatched detections
        for d_idx in unmatched_dets:
            det = dets[d_idx]
            self._create_track(det)

        # Remove dead tracks
        self._tracks = [t for t in self._tracks
                        if t.time_since_update <= self.max_age]

        # Return active tracks
        return [Track(t) for t in self._tracks
                if t.hits >= self.min_hits and t.time_since_update == 0]

    def best_track(self) -> Optional[Track]:
        """Get the best (highest-score, most-recently-updated) track."""
        active = [t for t in self._tracks
                  if t.time_since_update == 0 and t.hits >= self.min_hits]
        if not active:
            return None
        best = max(active, key=lambda t: (t.hits, t.score))
        return Track(best)

    def _match(self, dets: np.ndarray):
        """Greedy IoU matching between detections and tracks."""
        if len(dets) == 0 or len(self._tracks) == 0:
            return [], list(range(len(dets))), list(range(len(self._tracks)))

        # Compute IoU matrix
        n_dets = len(dets)
        n_trks = len(self._tracks)
        iou_matrix = np.zeros((n_dets, n_trks), dtype=np.float32)

        for d in range(n_dets):
            for t in range(n_trks):
                iou_matrix[d, t] = self._iou(dets[d, :4], self._tracks[t].bbox)

        # Greedy matching (highest IoU first)
        matched = []
        used_dets = set()
        used_trks = set()

        # Flatten and sort by IoU descending
        indices = np.argsort(-iou_matrix.ravel())
        for idx in indices:
            d = idx // n_trks
            t = idx % n_trks
            if d in used_dets or t in used_trks:
                continue
            if iou_matrix[d, t] < self.iou_threshold:
                break
            matched.append((d, t))
            used_dets.add(d)
            used_trks.add(t)

        unmatched_dets = [d for d in range(n_dets) if d not in used_dets]
        unmatched_trks = [t for t in range(n_trks) if t not in used_trks]
        return matched, unmatched_dets, unmatched_trks

    def _update_track(self, track: TrackState, det: np.ndarray):
        """Update a track with a matched detection."""
        cx = (det[0] + det[2]) / 2
        cy = (det[1] + det[3]) / 2
        w = det[2] - det[0]
        h = det[3] - det[1]

        # Update velocity (simple finite difference)
        old_cx, old_cy = track.state[0], track.state[1]
        alpha = 0.3
        track.state[4] = alpha * (cx - old_cx) + (1 - alpha) * track.state[4]  # vx
        track.state[5] = alpha * (cy - old_cy) + (1 - alpha) * track.state[5]  # vy

        # Update position
        track.state[0] = cx
        track.state[1] = cy
        track.state[2] = w
        track.state[3] = h

        # Update bbox
        track.bbox = det[:4].copy()
        track.score = float(det[4])
        track.class_id = int(det[5])
        track.hits += 1
        track.time_since_update = 0

        # EMA smoothing
        a = self.ema_alpha
        track.smooth_cx = a * cx + (1 - a) * track.smooth_cx if track.smooth_cx else cx
        track.smooth_cy = a * cy + (1 - a) * track.smooth_cy if track.smooth_cy else cy
        track.smooth_w = a * w + (1 - a) * track.smooth_w if track.smooth_w else w
        track.smooth_h = a * h + (1 - a) * track.smooth_h if track.smooth_h else h

    def _create_track(self, det: np.ndarray):
        """Create a new track from an unmatched detection."""
        cx = (det[0] + det[2]) / 2
        cy = (det[1] + det[3]) / 2
        w = det[2] - det[0]
        h = det[3] - det[1]

        state = TrackState(
            track_id=self._next_id,
            bbox=det[:4].copy(),
            score=float(det[4]),
            class_id=int(det[5]),
            hits=1,
            age=1,
            time_since_update=0,
            state=np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float32),
            smooth_cx=float(cx),
            smooth_cy=float(cy),
            smooth_w=float(w),
            smooth_h=float(h),
        )
        self._next_id += 1
        self._tracks.append(state)

    @staticmethod
    def _iou(box1, box2) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
        area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / max(union, 1e-6)

    @property
    def active_tracks(self) -> int:
        return len([t for t in self._tracks if t.time_since_update == 0])

    @property
    def total_tracks(self) -> int:
        return self._next_id - 1
