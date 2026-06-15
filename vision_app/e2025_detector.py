#!/usr/bin/env python3
"""
E2025 Detector - 2025 电赛 E 题视觉检测器 (v5.4).

Target paper structure:
  - Black background with white A4 paper
  - Thick black rectangular border on white paper
  - Gray concentric circle thin lines
  - Dark center dot
  - Blue-purple laser dot (during operation, ignored in target_only mode)

Key features:
  - TargetStabilizer for temporal smoothing and anti-jitter
  - V5.1: Quad point ordering & alignment (anti-flip)
  - V5.1: Adaptive EMA alpha based on confidence
  - V5.1: Relaxed hard rejection (both center AND area must jump)
  - V5.1: Ring detection ROI fallback
  - V5.3: RectifiedRingTracker — ring detection in perspective-corrected space
  - V5.3: Radial gradient search (not Hough-dependent)
  - V5.3: Ring follows quad movement via homography
  - V5.3: Projected ring polygon overlay (no jitter)
  - V5.4: ACQUIRE/TRACK state machine for fast reacquisition
  - V5.4: Radius profile search with peak selection (prefer outer ring)
  - V5.4: 2-frame pending confirmation to avoid locking inner ring
  - V5.4: Escape from wrong inner ring lock
  - V5.4: Relative peak thresholds (normalized_peak)
  - Multi-candidate scoring for border detection
  - ROI-constrained ring detection
  - Confidence-based hold mechanism

Usage:
    from e2025_detector import E2025Detector
    det = E2025Detector(target_only=True)
    result = det.detect(frame_bgr)
"""

import cv2
import numpy as np
import time
from collections import deque


# ------------------------------------------------------------------
# Quad point ordering & alignment helpers
# ------------------------------------------------------------------

def order_quad_points(pts):
    """Order 4 points into [top_left, top_right, bottom_right, bottom_left].

    Strategy:
      1. Sort by y to find top two and bottom two.
      2. Within each pair, sort by x to get left/right.
    """
    pts = np.array(pts, dtype=np.float32)
    idx = np.argsort(pts[:, 1])  # sort by y ascending
    top_two = pts[idx[:2]]
    bot_two = pts[idx[2:]]
    top_sorted = top_two[np.argsort(top_two[:, 0])]
    bot_sorted = bot_two[np.argsort(bot_two[:, 0])]
    return [top_sorted[0].tolist(), top_sorted[1].tolist(),
            bot_sorted[1].tolist(), bot_sorted[0].tolist()]


def align_quad_to_previous(curr_quad, prev_quad):
    """Align curr_quad point ordering to prev_quad.

    Tries 4 forward rotations + 4 reversed rotations of curr_quad,
    picks the permutation that minimises sum of squared distances
    to prev_quad.

    Returns:
        (aligned_quad, alignment_cost)
    """
    curr = order_quad_points(curr_quad)
    prev = np.array(prev_quad, dtype=np.float32)

    best = None
    best_cost = float('inf')
    for flip in (False, True):
        seq = list(reversed(curr)) if flip else list(curr)
        for rot in range(4):
            candidate = seq[rot:] + seq[:rot]
            cost = float(np.sum((np.array(candidate) - prev) ** 2))
            if cost < best_cost:
                best_cost = cost
                best = candidate

    return best, best_cost


class TargetStabilizer:
    """Temporal stabilizer for target detection results.  V5.1

    Maintains stable state across frames with:
    - Adaptive EMA smoothing for positions and sizes
    - Quad point ordering & alignment to prevent flipping
    - Relaxed jump rejection (both center AND area must jump)
    - Confidence-based hold mechanism
    - Multi-frame consistency check
    """

    def __init__(self,
                 ema_alpha=0.30,          # base alpha (fallback)
                 max_center_jump_px=90,   # V5.1: relaxed from 40
                 max_center_jump_ratio=0.08,
                 max_area_change_ratio=0.70,  # V5.1: relaxed from 0.40
                 max_rings_center_jump_px=70, # V5.1: relaxed from 25
                 max_rings_radius_change_ratio=0.50,  # V5.1: relaxed from 0.25
                 hold_frames=8,
                 consistency_frames=3):
        # Base EMA alpha (adaptive alpha overrides per-frame)
        self.ema_alpha = ema_alpha

        # Hard jump limits
        self.max_center_jump_px = max_center_jump_px
        self.max_center_jump_ratio = max_center_jump_ratio
        self.max_area_change_ratio = max_area_change_ratio
        self.max_rings_center_jump_px = max_rings_center_jump_px
        self.max_rings_radius_change_ratio = max_rings_radius_change_ratio

        # Hold mechanism
        self.hold_frames = hold_frames
        self.consistency_frames = consistency_frames

        # Stable state
        self.stable_frame = None       # {bbox, center, corners, area}
        self.stable_frame_center = None
        self.stable_frame_area = None
        self.stable_quad = None        # V5.1: aligned quad points [TL,TR,BR,BL]
        self.stable_rings_center = None
        self.stable_outer_radius = None
        self.stable_target_center = None

        # Confidence scores
        self.frame_confidence = 0.0
        self.rings_confidence = 0.0

        # Counters
        self.lost_count = 0
        self.frame_hold_count = 0
        self.rings_hold_count = 0
        self.rings_shrink_hold_count = 0  # V5.1: radius shrink hold
        self.frame_count = 0

        # Jump history for consistency check
        self._pending_rings_center = None
        self._pending_rings_count = 0

        # V5.1: quad alignment debug state
        self._debug_quad_order_fixed = False
        self._debug_quad_alignment_cost = 0.0
        self._debug_quad_before_align = []
        self._debug_quad_after_align = []

        # Last rejection reason
        self.rejected_reason = ''

        # ---- V5.2: outer circle lock / hysteresis ----
        self.locked_outer_radius = None
        self.locked_outer_center = None
        self.outer_lock_valid = False
        self.outer_switch_counter = 0      # consecutive frames with new radius candidate
        self._pending_switch_radius = None  # radius being counted for switch

        # V5.2: separate center/radius hold
        self.rings_radius_hold = False
        self.rings_center_hold = False
        self.rings_rejected_reason = ''

        # V5.2: 3-frame median buffer (only accepted entries)
        self._median_buf_cx = deque(maxlen=3)
        self._median_buf_cy = deque(maxlen=3)
        self._median_buf_r = deque(maxlen=3)

        # V5.2: previous frame_center for displacement compensation
        self._prev_frame_center = None

        # V5.2: debug fields for rings
        self._debug_raw_candidates_count = 0
        self._debug_cluster_count = 0
        self._debug_selected_outer_radius_raw = 0
        self._debug_outer_radius_ratio_to_locked = 0.0

    def update_frame(self, candidate, img_w, img_h):
        """Update frame/border detection with stabilization.  V5.1

        Args:
            candidate: dict with {found, bbox, center, corners, area, score} or None
            img_w, img_h: image dimensions

        Returns:
            stabilized frame dict
        """
        self.frame_count += 1

        if candidate is None or not candidate.get('found'):
            self.lost_count += 1
            self.frame_hold_count += 1
            if self.frame_hold_count <= self.hold_frames and self.stable_frame is not None:
                self.frame_confidence *= 0.9
                self.rejected_reason = 'no_candidate_hold'
                return self.stable_frame
            else:
                self.frame_confidence = 0.0
                self.rejected_reason = 'lost'
                return {'found': False, 'bbox': [0, 0, 0, 0], 'center': [0, 0],
                        'corners': [], 'area': 0.0, 'method': 'none'}

        # Reset lost counter
        self.lost_count = 0
        self.frame_hold_count = 0

        new_center = np.array(candidate['center'], dtype=np.float32)
        new_area = candidate['area']
        new_bbox = candidate['bbox']

        # V5.1: order quad corners before any use
        if candidate.get('corners') and len(candidate['corners']) == 4:
            ordered = order_quad_points(candidate['corners'])
            self._debug_quad_before_align = [list(p) for p in candidate['corners']]
            self._debug_quad_order_fixed = (ordered != list(candidate['corners']))
            candidate = dict(candidate)
            candidate['corners'] = ordered
        else:
            self._debug_quad_before_align = []
            self._debug_quad_order_fixed = False

        # First frame: accept directly
        if self.stable_frame is None:
            self._accept_frame(candidate)
            self.rejected_reason = ''
            self._debug_quad_after_align = [list(p) for p in self.stable_frame.get('corners', [])]
            return self.stable_frame

        # V5.1: align to previous stable quad
        if (candidate.get('corners') and len(candidate['corners']) == 4
                and self.stable_quad is not None and len(self.stable_quad) == 4):
            aligned, cost = align_quad_to_previous(candidate['corners'], self.stable_quad)
            candidate['corners'] = aligned
            self._debug_quad_alignment_cost = round(cost, 1)
            self._debug_quad_after_align = [list(p) for p in aligned]
        else:
            self._debug_quad_alignment_cost = 0.0
            self._debug_quad_after_align = [list(p) for p in candidate.get('corners', [])]

        # --- V5.1 relaxed hard rejection ---
        # Only reject when BOTH center jump AND area jump are large.
        old_center = np.array(self.stable_frame_center, dtype=np.float32)
        center_dist = float(np.linalg.norm(new_center - old_center))
        max_jump = max(self.max_center_jump_px, img_w * self.max_center_jump_ratio)
        area_ratio = new_area / max(self.stable_frame_area, 1)

        big_center = center_dist > max_jump
        big_area = (area_ratio > (1 + self.max_area_change_ratio)
                    or area_ratio < (1 - self.max_area_change_ratio))

        if big_center and big_area:
            # Both jumped → hard reject (require consistency)
            if self._pending_rings_center is not None:
                pending_dist = float(np.linalg.norm(new_center - self._pending_rings_center))
                if pending_dist < max_jump:
                    self._pending_rings_count += 1
                else:
                    self._pending_rings_center = new_center
                    self._pending_rings_count = 1
            else:
                self._pending_rings_center = new_center
                self._pending_rings_count = 1

            if self._pending_rings_count >= self.consistency_frames:
                self._accept_frame(candidate)
                self._pending_rings_center = None
                self._pending_rings_count = 0
                self.rejected_reason = ''
            else:
                self.frame_confidence *= 0.9
                self.rejected_reason = (f'center_area_both_jump_'
                                        f'c{center_dist:.0f}px_a{area_ratio:.2f}')
                return self.stable_frame
        elif big_center:
            # Center jumped but area is normal → accept (normal movement)
            self._accept_frame(candidate)
            self.rejected_reason = ''
        elif big_area:
            # Area changed but center is close → accept (scale change)
            self._accept_frame(candidate)
            self.rejected_reason = ''
        else:
            # Normal: accept with EMA smoothing
            self._accept_frame(candidate)
            self.rejected_reason = ''

        return self.stable_frame

    def _get_frame_alpha(self):
        """V5.1: adaptive alpha based on frame confidence."""
        c = self.frame_confidence
        if c >= 0.75:
            return 0.65
        elif c >= 0.45:
            return 0.45
        else:
            return self.ema_alpha  # base fallback for very low confidence

    def _accept_frame(self, candidate):
        """Accept a frame candidate with adaptive EMA smoothing.  V5.1"""
        alpha = self._get_frame_alpha()
        new_center = np.array(candidate['center'], dtype=np.float32)

        if self.stable_frame_center is None:
            self.stable_frame_center = candidate['center']
            self.stable_frame_area = candidate['area']
            self.stable_frame = dict(candidate)
            self.stable_quad = list(candidate.get('corners', []))
        else:
            old_center = np.array(self.stable_frame_center, dtype=np.float32)
            smoothed = old_center * (1 - alpha) + new_center * alpha
            self.stable_frame_center = smoothed.tolist()
            self.stable_frame_area = self.stable_frame_area * (1 - alpha) + candidate['area'] * alpha

            # V5.1: update corners with EMA (already ordered+aligned by caller)
            if candidate.get('corners') and len(candidate['corners']) == 4:
                if self.stable_frame.get('corners') and len(self.stable_frame['corners']) == 4:
                    old_corners = np.array(self.stable_frame['corners'], dtype=np.float32)
                    new_corners = np.array(candidate['corners'], dtype=np.float32)
                    smoothed_corners = old_corners * (1 - alpha) + new_corners * alpha
                    self.stable_frame = {
                        'found': True,
                        'bbox': candidate['bbox'],
                        'center': self.stable_frame_center,
                        'corners': smoothed_corners.tolist(),
                        'area': self.stable_frame_area,
                        'method': candidate.get('method', 'white_inner'),
                    }
                    self.stable_quad = smoothed_corners.tolist()
                else:
                    self.stable_frame = dict(candidate)
                    self.stable_frame['center'] = self.stable_frame_center
                    self.stable_frame['area'] = self.stable_frame_area
                    self.stable_quad = list(candidate['corners'])
            else:
                self.stable_frame = dict(candidate)
                self.stable_frame['center'] = self.stable_frame_center
                self.stable_frame['area'] = self.stable_frame_area

        self.frame_confidence = min(1.0, self.frame_confidence + 0.15)

    def _get_rings_alpha(self):
        """V5.1: adaptive alpha based on rings confidence."""
        c = self.rings_confidence
        if c >= 0.75:
            return 0.60
        elif c >= 0.45:
            return 0.40
        else:
            return self.ema_alpha  # base fallback

    def _select_outer_ring_v52(self, valid_rings, frame_center):
        """V5.2: scoring-based outer circle selection.

        Score = 0.40 * radius_similarity_to_prev
              + 0.25 * center_similarity_to_prev
              + 0.20 * radius_large_score
              + 0.15 * center_near_frame_center_score

        If no previous/locked radius, fall back to largest.
        """
        if not valid_rings:
            return None
        if len(valid_rings) == 1:
            return valid_rings[0]

        # Reference radius: prefer locked, then stable, then None
        ref_r = self.locked_outer_radius if self.outer_lock_valid else self.stable_outer_radius
        ref_c = self.locked_outer_center if self.outer_lock_valid else self.stable_rings_center

        # No history → pick largest
        if ref_r is None:
            return max(valid_rings, key=lambda r: r['radius'])

        max_r = max(r['radius'] for r in valid_rings)
        max_c_dist = 1.0  # will be computed

        # Pre-compute center distances for normalisation
        if ref_c is not None:
            c_dists = [float(np.hypot(r['center'][0] - ref_c[0],
                                      r['center'][1] - ref_c[1]))
                       for r in valid_rings]
            max_c_dist = max(max(c_dists), 1.0)
        if frame_center is not None:
            fc_dists = [float(np.hypot(r['center'][0] - frame_center[0],
                                       r['center'][1] - frame_center[1]))
                        for r in valid_rings]
            max_fc_dist = max(max(fc_dists), 1.0)
        else:
            fc_dists = [0.0] * len(valid_rings)
            max_fc_dist = 1.0

        best_ring = None
        best_score = -1.0
        for i, ring in enumerate(valid_rings):
            r = ring['radius']
            # 1. radius similarity to ref (0-1, 1=identical)
            r_sim = max(0.0, 1.0 - abs(r - ref_r) / max(ref_r, 1))
            # 2. center similarity to ref (0-1, 1=identical)
            c_sim = max(0.0, 1.0 - c_dists[i] / max_c_dist) if ref_c is not None else 0.5
            # 3. radius large score (0-1, 1=largest)
            r_large = r / max(max_r, 1)
            # 4. center near frame center (0-1, 1=at frame center)
            fc_sim = max(0.0, 1.0 - fc_dists[i] / max_fc_dist) if frame_center is not None else 0.5

            score = 0.40 * r_sim + 0.25 * c_sim + 0.20 * r_large + 0.15 * fc_sim
            if score > best_score:
                best_score = score
                best_ring = ring

        return best_ring

    def _apply_outer_lock(self, selected_radius, selected_center):
        """V5.2: outer circle lock / hysteresis.

        Returns:
            (accepted: bool, reason: str)
        """
        # First lock
        if not self.outer_lock_valid:
            self.locked_outer_radius = selected_radius
            self.locked_outer_center = list(selected_center)
            self.outer_lock_valid = True
            self.outer_switch_counter = 0
            self._pending_switch_radius = None
            return True, 'lock_init'

        lr = self.locked_outer_radius
        ratio = selected_radius / max(lr, 1)

        # Sudden shrink → likely jumped to inner circle
        if ratio < 0.65:
            return False, 'too_small_vs_locked'

        # Sudden grow → likely border/noise circle
        if ratio > 1.35:
            return False, 'too_large_vs_locked'

        # Within 20% of locked → normal accept
        if 0.80 <= ratio <= 1.20:
            self.outer_switch_counter = 0
            self._pending_switch_radius = None
            return True, 'within_lock_range'

        # Outside 20% but within [0.65, 1.35] → need 3 consecutive frames
        if self._pending_switch_radius is not None:
            pending_ratio = abs(selected_radius - self._pending_switch_radius) / max(self._pending_switch_radius, 1)
            if pending_ratio < 0.15:
                self.outer_switch_counter += 1
            else:
                self._pending_switch_radius = selected_radius
                self.outer_switch_counter = 1
        else:
            self._pending_switch_radius = selected_radius
            self.outer_switch_counter = 1

        if self.outer_switch_counter >= 3:
            self.locked_outer_radius = selected_radius
            self.locked_outer_center = list(selected_center)
            self.outer_switch_counter = 0
            self._pending_switch_radius = None
            return True, 'lock_switched'

        return False, f'pending_switch_{self.outer_switch_counter}/3'

    def update_rings(self, rings_result, frame_center, frame_bbox):
        """Update rings detection with stabilization.  V5.2

        Changes from V5.1:
        - Scoring-based outer circle selection (not just max radius)
        - Outer circle lock / hysteresis to prevent inner/outer jumping
        - Separate center/radius alpha
        - Frame displacement compensation for ring center
        - 3-frame median filter on accepted output
        - Decoupled center_hold / radius_hold
        """
        self._debug_raw_candidates_count = len(rings_result.get('rings', []))

        # --- No detection → hold ---
        if not rings_result.get('found') or not rings_result.get('rings'):
            self.rings_hold_count += 1
            if self.rings_hold_count <= self.hold_frames and self.stable_rings_center is not None:
                self.rings_confidence *= 0.9
                self.rings_rejected_reason = 'no_detection_hold'
                return {
                    'found': True,
                    'center': self.stable_rings_center,
                    'rings': [{'center': self.stable_rings_center,
                               'radius': int(self.stable_outer_radius),
                               'source': 'hold'}],
                    'mask_area': 0,
                    'method': 'hold',
                    'score': self.rings_confidence,
                }
            else:
                self.rings_confidence = 0.0
                self.rings_rejected_reason = 'lost'
                return {'found': False, 'center': [0, 0], 'rings': [],
                        'mask_area': 0, 'method': 'none', 'score': 0.0}

        self.rings_hold_count = 0

        # --- Filter rings within frame bbox ---
        if frame_bbox:
            fx1, fy1, fx2, fy2 = frame_bbox
            valid_rings = []
            for ring in rings_result.get('rings', []):
                rc = ring['center']
                r = ring['radius']
                if fx1 < rc[0] < fx2 and fy1 < rc[1] < fy2:
                    if (rc[0] - r > fx1 - 10 and rc[0] + r < fx2 + 10 and
                            rc[1] - r > fy1 - 10 and rc[1] + r < fy2 + 10):
                        valid_rings.append(ring)
        else:
            valid_rings = rings_result.get('rings', [])

        if not valid_rings:
            self.rings_confidence *= 0.8
            self.rings_rejected_reason = 'no_valid_rings'
            return {'found': False, 'center': [0, 0], 'rings': [],
                    'mask_area': 0, 'method': 'none', 'score': 0.0}

        self._debug_cluster_count = len(valid_rings)

        # --- V5.2: scoring-based outer circle selection ---
        selected = self._select_outer_ring_v52(valid_rings, frame_center)
        raw_center = np.array(selected['center'], dtype=np.float32)
        raw_radius = selected['radius']

        self._debug_selected_outer_radius_raw = raw_radius

        # --- V5.2: frame displacement compensation ---
        predicted_center = raw_center.copy()
        if (frame_center is not None and self._prev_frame_center is not None
                and self.stable_rings_center is not None):
            fdx = frame_center[0] - self._prev_frame_center[0]
            fdy = frame_center[1] - self._prev_frame_center[1]
            if abs(fdx) < 30 and abs(fdy) < 30:  # sanity limit
                predicted_center = np.array(self.stable_rings_center, dtype=np.float32) + np.array([fdx, fdy])

        if frame_center is not None:
            self._prev_frame_center = list(frame_center)

        # --- V5.2: outer circle lock / hysteresis ---
        lock_ok, lock_reason = self._apply_outer_lock(raw_radius, raw_center)
        self._debug_outer_radius_ratio_to_locked = round(
            raw_radius / max(self.locked_outer_radius or 1, 1), 3)

        # First time: accept directly
        if self.stable_rings_center is None:
            self._accept_rings_v52(raw_center, raw_radius, is_first=True)
            self.rings_rejected_reason = ''
            self.rings_radius_hold = False
            self.rings_center_hold = False
        elif not lock_ok:
            # Lock rejected → hold both
            self.rings_radius_hold = True
            self.rings_center_hold = True
            self.rings_rejected_reason = lock_reason
            self.rings_confidence *= 0.9
        else:
            # Lock OK → evaluate center and radius separately
            old_center = np.array(self.stable_rings_center, dtype=np.float32)
            center_dist_to_stable = float(np.linalg.norm(raw_center - old_center))
            center_dist_to_predicted = float(np.linalg.norm(raw_center - predicted_center))
            radius_ratio = raw_radius / max(self.stable_outer_radius, 1)

            # --- Center decision ---
            big_center_jump = center_dist_to_stable > self.max_rings_center_jump_px
            if big_center_jump:
                # Big center jump → hold center, don't update
                self.rings_center_hold = True
            else:
                self.rings_center_hold = False

            # --- Radius decision ---
            big_radius_jump = (radius_ratio > (1 + self.max_rings_radius_change_ratio)
                               or radius_ratio < (1 - self.max_rings_radius_change_ratio))
            if big_radius_jump:
                self.rings_radius_hold = True
                self.rings_shrink_hold_count += 1
            else:
                self.rings_radius_hold = False
                self.rings_shrink_hold_count = 0

            # --- Apply updates ---
            if not self.rings_center_hold and not self.rings_radius_hold:
                self._accept_rings_v52(raw_center, raw_radius,
                                       center_dist_to_predicted=center_dist_to_predicted)
                self.rings_rejected_reason = ''
            elif not self.rings_center_hold and self.rings_radius_hold:
                # Update center only, hold radius
                self._accept_rings_v52(raw_center, self.stable_outer_radius,
                                       center_dist_to_predicted=center_dist_to_predicted,
                                       skip_radius=True)
                self.rings_rejected_reason = 'radius_hold'
            elif self.rings_center_hold and not self.rings_radius_hold:
                # Update radius only, hold center
                self._accept_rings_v52(old_center, raw_radius, skip_center=True)
                self.rings_rejected_reason = 'center_hold'
            else:
                # Both hold
                self.rings_confidence *= 0.9
                self.rings_rejected_reason = 'both_hold'

        # --- V5.2: 3-frame median filter on output ---
        if self.stable_rings_center is not None:
            self._median_buf_cx.append(self.stable_rings_center[0])
            self._median_buf_cy.append(self.stable_rings_center[1])
            self._median_buf_r.append(self.stable_outer_radius)

            if len(self._median_buf_cx) >= 2:
                out_cx = float(np.median(list(self._median_buf_cx)))
                out_cy = float(np.median(list(self._median_buf_cy)))
                out_r = float(np.median(list(self._median_buf_r)))
            else:
                out_cx = self.stable_rings_center[0]
                out_cy = self.stable_rings_center[1]
                out_r = self.stable_outer_radius
        else:
            out_cx, out_cy, out_r = 0, 0, 0

        # Build result
        return {
            'found': True,
            'center': [out_cx, out_cy],
            'rings': valid_rings,
            'mask_area': rings_result.get('mask_area', 0),
            'method': rings_result.get('method', 'unknown'),
            'score': self.rings_confidence,
        }

    def _accept_rings_v52(self, new_center, new_radius, is_first=False,
                           center_dist_to_predicted=0.0,
                           skip_center=False, skip_radius=False):
        """V5.2: accept rings with separate center/radius alpha + median buffer.

        - center alpha: 0.35 (or distance-adaptive)
        - radius alpha: 0.25
        - Only writes to median buffer when both are accepted
        """
        if is_first:
            self.stable_rings_center = list(new_center)
            self.stable_outer_radius = new_radius
            self.rings_confidence = min(1.0, self.rings_confidence + 0.15)
            return

        # --- Center alpha: distance-adaptive ---
        if not skip_center:
            if center_dist_to_predicted < 15:
                alpha_c = 0.30  # close → trust stable more
            elif center_dist_to_predicted < 40:
                alpha_c = 0.45  # moderate move
            else:
                alpha_c = 0.55  # large move → trust raw more
            old_c = np.array(self.stable_rings_center, dtype=np.float32)
            smoothed_c = old_c * (1 - alpha_c) + new_center * alpha_c
            self.stable_rings_center = smoothed_c.tolist()

        # --- Radius alpha: fixed low ---
        if not skip_radius:
            alpha_r = 0.25
            self.stable_outer_radius = self.stable_outer_radius * (1 - alpha_r) + new_radius * alpha_r

        self.rings_confidence = min(1.0, self.rings_confidence + 0.1)

    def compute_target_center(self, rings_center, dot_center):
        """Compute final target center with stabilization.  V5.1

        Returns:
            (target_center, center_source)
        """
        # V5.1: determine source with RINGS_HOLD awareness
        source = 'none'
        if rings_center is not None and dot_center is not None:
            rx, ry = rings_center
            dx, dy = dot_center
            dist = float(np.hypot(dx - rx, dy - ry))
            max_r = max(self.stable_outer_radius or 30, 10)
            agree_px = max(15.0, max_r * 0.08)

            if dist <= agree_px:
                target = [0.3 * rx + 0.7 * dx, 0.3 * ry + 0.7 * dy]
                source = 'dot_weighted'
            else:
                target = list(rings_center)
                source = 'rings_dot_rejected'
        elif rings_center is not None:
            target = list(rings_center)
            source = 'rings'
        elif dot_center is not None:
            target = list(dot_center)
            source = 'dot'
        else:
            return None, 'none'

        # V5.1: adaptive alpha for target center EMA
        if self.stable_target_center is not None:
            c = max(self.frame_confidence, self.rings_confidence)
            if c >= 0.75:
                alpha = 0.60
            elif c >= 0.45:
                alpha = 0.40
            else:
                alpha = self.ema_alpha
            old = np.array(self.stable_target_center, dtype=np.float32)
            new = np.array(target, dtype=np.float32)
            smoothed = old * (1 - alpha) + new * alpha
            self.stable_target_center = smoothed.tolist()
        else:
            self.stable_target_center = target

        return self.stable_target_center, source

    def get_status(self, frame_found, rings_found):
        """Get status string based on current state.  V5.2"""
        if frame_found and rings_found:
            if self.rings_hold_count > 0 and self.rings_hold_count <= self.hold_frames:
                return 'RINGS_HOLD'
            if self.rings_radius_hold and not self.rings_center_hold:
                return 'RINGS_RADIUS_HOLD'
            if self.rings_center_hold and not self.rings_radius_hold:
                return 'RINGS_CENTER_HOLD'
            if self.rings_center_hold and self.rings_radius_hold:
                return 'RINGS_HOLD'
            return 'OK'
        elif frame_found:
            if self.rings_hold_count > 0 and self.rings_hold_count <= self.hold_frames:
                return 'FRAME_ONLY_HOLD'
            return 'FRAME_ONLY'
        else:
            if self.frame_hold_count > 0 and self.frame_hold_count <= self.hold_frames:
                return 'LOW_CONF_HOLD'
            return 'LOST'

    def get_debug_info(self):
        """Get debug information dict.  V5.2"""
        return {
            'frame_confidence': round(self.frame_confidence, 3),
            'rings_confidence': round(self.rings_confidence, 3),
            'frame_hold_count': self.frame_hold_count,
            'rings_hold_count': self.rings_hold_count,
            'rings_shrink_hold_count': self.rings_shrink_hold_count,
            'lost_count': self.lost_count,
            'rejected_reason': self.rejected_reason,
            'quad_order_fixed': self._debug_quad_order_fixed,
            'quad_alignment_cost': self._debug_quad_alignment_cost,
            'quad_points_before_align': self._debug_quad_before_align,
            'quad_points_after_align': self._debug_quad_after_align,
            # V5.2 ring debug
            'outer_circle_raw_candidates_count': self._debug_raw_candidates_count,
            'outer_circle_cluster_count': self._debug_cluster_count,
            'selected_outer_radius_raw': self._debug_selected_outer_radius_raw,
            'stable_outer_radius': round(self.stable_outer_radius, 1) if self.stable_outer_radius else 0,
            'outer_radius_ratio_to_locked': self._debug_outer_radius_ratio_to_locked,
            'outer_lock_valid': self.outer_lock_valid,
            'outer_switch_counter': self.outer_switch_counter,
            'rings_radius_hold': self.rings_radius_hold,
            'rings_center_hold': self.rings_center_hold,
            'rings_rejected_reason': self.rings_rejected_reason,
            'locked_outer_radius': round(self.locked_outer_radius, 1) if self.locked_outer_radius else 0,
        }

    def reset(self):
        """Reset all stable state.  V5.2"""
        self.stable_frame = None
        self.stable_frame_center = None
        self.stable_frame_area = None
        self.stable_quad = None
        self.stable_rings_center = None
        self.stable_outer_radius = None
        self.stable_target_center = None
        self.frame_confidence = 0.0
        self.rings_confidence = 0.0
        self.lost_count = 0
        self.frame_hold_count = 0
        self.rings_hold_count = 0
        self.rings_shrink_hold_count = 0
        self._pending_rings_center = None
        self._pending_rings_count = 0
        self._debug_quad_order_fixed = False
        self._debug_quad_alignment_cost = 0.0
        self._debug_quad_before_align = []
        self._debug_quad_after_align = []
        self.rejected_reason = ''
        # V5.2
        self.locked_outer_radius = None
        self.locked_outer_center = None
        self.outer_lock_valid = False
        self.outer_switch_counter = 0
        self._pending_switch_radius = None
        self.rings_radius_hold = False
        self.rings_center_hold = False
        self.rings_rejected_reason = ''
        self._median_buf_cx.clear()
        self._median_buf_cy.clear()
        self._median_buf_r.clear()
        self._prev_frame_center = None
        self._debug_raw_candidates_count = 0
        self._debug_cluster_count = 0
        self._debug_selected_outer_radius_raw = 0
        self._debug_outer_radius_ratio_to_locked = 0.0


class RectifiedRingTracker:
    """V5.4: Ring tracker with ACQUIRE/TRACK state machine.

    States:
      ACQUIRE       — large-range search, prefer outer ring, 2-frame confirm
      TRACK         — small-range local search with EMA (V5.3 behaviour)
      PROJECTED_HOLD — using old local circle re-projected through current H
      LOST          — no stable_quad
    """

    # ---- state constants ----
    ACQUIRE = 'ACQUIRE'
    TRACK = 'TRACK'
    PROJECTED_HOLD = 'PROJECTED_HOLD'
    LOST = 'LOST'

    def __init__(self, rectified_w=400, rectified_h=300):
        self.rw = rectified_w
        self.rh = rectified_h
        self._min_dim = min(rectified_w, rectified_h)

        # --- state machine ---
        self.ring_state = self.LOST

        # Local state (rectified pixel coordinates)
        self.local_center = None    # (cx, cy)
        self.local_radius = None
        self.locked_valid = False
        self.confidence = 0.0

        # Counters
        self.good_count = 0         # consecutive good frames in TRACK
        self.bad_count = 0          # consecutive bad frames in TRACK
        self.acquire_count = 0      # frames spent in ACQUIRE
        self.projected_hold_count = 0

        # Pending candidate (ACQUIRE 2-frame confirmation)
        self.pending_center = None
        self.pending_radius = None
        self.pending_score = 0.0
        self.pending_count = 0

        # Image-space output
        self.image_center = None
        self.image_radius = None
        self.projected_pts = None

        # Homography cache
        self._H = None
        self._H_inv = None

        # Outer expected range (rectified px)
        self.outer_r_min = int(self._min_dim * 0.28)
        self.outer_r_max = int(self._min_dim * 0.48)
        self._acquire_relaxed = False
        self._relax_counter = 0

        # Escape tracking
        self._inner_lock_frames = 0
        self._outer_peak_seen_frames = 0

        # Gradient cache (per-frame, cleared on update)
        self._grad_norm = None
        self._edges = None

        # Debug
        self._dbg = {}

    # ================================================================
    # Main entry
    # ================================================================

    def update(self, frame_bgr, stable_quad, gray=None):
        """Main entry.  V5.4"""
        # --- no quad → LOST ---
        if stable_quad is None or len(stable_quad) != 4:
            self.ring_state = self.LOST
            self._dbg = {'ring_state': self.LOST, 'homography_valid': False}
            return self._make_empty_result()

        # --- compute homography ---
        H, H_inv = self._compute_homography(stable_quad)
        if H is None:
            self.ring_state = self.LOST
            self._dbg = {'ring_state': self.LOST, 'homography_valid': False}
            return self._make_empty_result()
        self._H = H
        self._H_inv = H_inv

        # --- warp to rectified ---
        if gray is None:
            blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        rectified = cv2.warpPerspective(gray, H, (self.rw, self.rh))

        # --- pre-compute gradient (shared by acquire & track) ---
        self._prepare_gradient(rectified)

        # --- state machine ---
        if self.ring_state == self.LOST:
            self.ring_state = self.ACQUIRE
            self.acquire_count = 0

        if self.ring_state == self.ACQUIRE:
            result = self._do_acquire(rectified, H_inv)
        elif self.ring_state == self.TRACK:
            result = self._do_track(rectified, H_inv)
        elif self.ring_state == self.PROJECTED_HOLD:
            result = self._do_projected_hold(rectified, H_inv)
        else:
            result = self._make_empty_result()

        return result

    # ================================================================
    # ACQUIRE mode
    # ================================================================

    def _do_acquire(self, rectified, H_inv):
        """Large-range search, prefer outer ring, 2-frame confirm."""
        self.acquire_count += 1

        # Relax radius range after 5 frames of nothing
        if self.acquire_count > 5 and not self._acquire_relaxed:
            self._acquire_relaxed = True

        r_min = self.outer_r_min
        r_max = self.outer_r_max
        if self._acquire_relaxed:
            r_min = int(self._min_dim * 0.20)
            r_max = int(self._min_dim * 0.50)

        # Coarse center search
        best_cx, best_cy, profile, peaks = self._acquire_outer_ring(
            rectified, r_min, r_max)

        n_peaks = len(peaks)
        self._dbg['acquire_peak_count'] = n_peaks
        self._dbg['acquire_candidate_count'] = (13 * 13)  # coarse grid

        # Select best outer peak
        selected = self._select_outer_peak(peaks)

        if selected is None:
            # No valid peak
            self.pending_count = 0
            self.pending_center = None
            self.pending_radius = None
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_ACQUIRE', method='acquire_no_peak'))
            if self.locked_valid and self.local_center is not None:
                # Can still project old local
                self._project_to_image(H_inv)
                self._dbg['projected_hold'] = True
                if self.image_center is not None:
                    return self._build_result('rectified_projected_hold')
            return self._make_empty_result()

        sel_cx, sel_cy, sel_r, sel_score, sel_norm = selected

        # Check if it's in outer expected range
        in_outer_range = self.outer_r_min <= sel_r <= self.outer_r_max

        # Pending confirmation
        if (self.pending_center is not None and self.pending_radius is not None):
            dc = float(np.hypot(sel_cx - self.pending_center[0],
                                sel_cy - self.pending_center[1]))
            dr_ratio = abs(sel_r - self.pending_radius) / max(self.pending_radius, 1)
            if dc < 12 and dr_ratio < 0.08:
                self.pending_count += 1
            else:
                # New candidate — if it's bigger and valid, switch pending
                if sel_r > self.pending_radius and in_outer_range:
                    self.pending_center = (sel_cx, sel_cy)
                    self.pending_radius = sel_r
                    self.pending_score = sel_score
                    self.pending_count = 1
                else:
                    self.pending_count = 1
                    self.pending_center = (sel_cx, sel_cy)
                    self.pending_radius = sel_r
                    self.pending_score = sel_score
        else:
            self.pending_center = (sel_cx, sel_cy)
            self.pending_radius = sel_r
            self.pending_score = sel_score
            self.pending_count = 1

        # Need 2 frames to lock (1 if very strong and in outer range)
        can_lock = False
        if self.pending_count >= 2 and in_outer_range:
            can_lock = True
        elif (self.pending_count >= 1 and sel_norm > 3.0
              and in_outer_range):
            can_lock = True  # strong single-frame pre-lock

        if can_lock:
            self._accept_lock(sel_cx, sel_cy, sel_r)
            self.ring_state = self.TRACK
            self.good_count = 1
            self.bad_count = 0
            self._acquire_relaxed = False
            self._relax_counter = 0
            self._project_to_image(H_inv)
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_RECTIFIED_OK', method='acquire_locked'))
            return self._build_result('rectified_radial')
        else:
            # Still pending — project old local if available, else empty
            if self.locked_valid and self.local_center is not None:
                self._project_to_image(H_inv)
                self._dbg['projected_hold'] = True
                self._dbg.update(self._debug_common(rectified, H_inv,
                                                    'RINGS_LOCK_PENDING', method='acquire_pending'))
                return self._build_result('rectified_projected_hold')
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_ACQUIRE', method='acquire_searching'))
            return self._make_empty_result()

    def _acquire_outer_ring(self, rectified, r_min, r_max):
        """Coarse-to-fine search for outer ring in rectified image.

        Returns:
            (best_cx, best_cy, profile, peaks)
            profile = list of (radius, score) for best center
            peaks = list of (radius, score, norm_peak)
        """
        h, w = rectified.shape[:2]

        # --- coarse center search (step 8) ---
        cx_offsets_coarse = list(range(-60, 61, 8))
        cy_offsets_coarse = list(range(-45, 46, 8))
        center_x, center_y = w / 2.0, h / 2.0

        best_score = -1.0
        best_cx = center_x
        best_cy = center_y

        for dx in cx_offsets_coarse:
            for dy in cy_offsets_coarse:
                cx = center_x + dx
                cy = center_y + dy
                if cx < 10 or cx > w - 10 or cy < 10 or cy > h - 10:
                    continue
                # Quick score: just test a few radii
                quick_rs = [r_min, (r_min + r_max) // 2, r_max]
                total = 0.0
                for r in quick_rs:
                    if cx - r < 2 or cx + r > w - 2 or cy - r < 2 or cy + r > h - 2:
                        continue
                    total += self._score_circle_gradient(self._grad_norm, self._edges,
                                                        cx, cy, r)
                avg = total / max(len(quick_rs), 1)
                if avg > best_score:
                    best_score = avg
                    best_cx = cx
                    best_cy = cy

        # --- fine center refinement (step 3) ---
        for dx in range(-9, 10, 3):
            for dy in range(-9, 10, 3):
                cx = best_cx + dx
                cy = best_cy + dy
                if cx < 10 or cx > w - 10 or cy < 10 or cy > h - 10:
                    continue
                quick_rs = [r_min, (r_min + r_max) // 2, r_max]
                total = 0.0
                for r in quick_rs:
                    if cx - r < 2 or cx + r > w - 2 or cy - r < 2 or cy + r > h - 2:
                        continue
                    total += self._score_circle_gradient(self._grad_norm, self._edges,
                                                        cx, cy, r)
                avg = total / max(len(quick_rs), 1)
                if avg > best_score:
                    best_score = avg
                    best_cx = cx
                    best_cy = cy

        # --- radius profile at best center ---
        profile = self._radius_profile_search(best_cx, best_cy, r_min, r_max)

        # --- find peaks ---
        peaks = self._find_peaks(profile)

        self._dbg['acquire_selected_radius'] = int(round(peaks[0][0])) if peaks else 0
        self._dbg['acquire_selected_score'] = round(peaks[0][1], 3) if peaks else 0.0
        self._dbg['acquire_selected_normalized_peak'] = round(peaks[0][2], 2) if peaks else 0.0
        self._dbg['rectified_best_center'] = [round(best_cx, 1), round(best_cy, 1)]
        self._dbg['rectified_candidate_count'] = len(cx_offsets_coarse) * len(cy_offsets_coarse)
        self._dbg['outer_expected_r_min'] = self.outer_r_min
        self._dbg['outer_expected_r_max'] = self.outer_r_max

        return best_cx, best_cy, profile, peaks

    def _radius_profile_search(self, cx, cy, r_min, r_max):
        """Scan radius range and return [(radius, score), ...]."""
        profile = []
        step = max(2, int((r_max - r_min) / 60))
        for r in range(max(10, r_min), r_max, step):
            if cx - r < 2 or cx + r > self.rw - 2 or cy - r < 2 or cy + r > self.rh - 2:
                continue
            s = self._score_circle_gradient(self._grad_norm, self._edges, cx, cy, r)
            profile.append((r, s))
        return profile

    def _find_peaks(self, profile):
        """Find local peaks in radius profile.

        Returns list of (radius, score, normalized_peak) sorted by radius desc.
        """
        if len(profile) < 5:
            return []

        radii = np.array([p[0] for p in profile], dtype=np.float32)
        scores = np.array([p[1] for p in profile], dtype=np.float32)

        med = float(np.median(scores))
        std = float(np.std(scores))
        abs_min = 0.03

        # Find local maxima
        peaks = []
        for i in range(1, len(scores) - 1):
            if scores[i] > scores[i - 1] and scores[i] > scores[i + 1]:
                if scores[i] < abs_min:
                    continue
                norm_peak = (scores[i] - med) / (std + 1e-6)
                # Penalise radii too close to boundary
                boundary_penalty = 0.0
                if radii[i] > self._min_dim * 0.46:
                    boundary_penalty = 0.5
                norm_peak -= boundary_penalty
                peaks.append((float(radii[i]), float(scores[i]), float(norm_peak)))

        # Sort by radius descending (prefer outer)
        peaks.sort(key=lambda p: p[0], reverse=True)
        return peaks

    def _select_outer_peak(self, peaks):
        """Select the best outer ring peak.

        Prefer largest radius that meets thresholds.
        Returns (cx, cy, r, score, norm_peak) or None.
        """
        if not peaks:
            return None

        strong_thresh = 2.0
        weak_thresh = 1.2

        # Already sorted by radius desc
        for r, score, norm in peaks:
            if r < self.outer_r_min:
                continue  # too small — inner ring
            if norm >= strong_thresh:
                # Strong outer peak — select it
                return (self._dbg.get('rectified_best_center', [self.rw / 2, self.rh / 2])[0],
                        self._dbg.get('rectified_best_center', [self.rw / 2, self.rh / 2])[1],
                        r, score, norm)

        # No strong outer — check for weak outer
        for r, score, norm in peaks:
            if r < self.outer_r_min:
                continue
            if norm >= weak_thresh:
                return (self._dbg.get('rectified_best_center', [self.rw / 2, self.rh / 2])[0],
                        self._dbg.get('rectified_best_center', [self.rw / 2, self.rh / 2])[1],
                        r, score, norm)

        # All peaks are inner — don't lock
        return None

    # ================================================================
    # TRACK mode
    # ================================================================

    def _do_track(self, rectified, H_inv):
        """Small-range local search (V5.3 behaviour) with escape logic."""
        prior_cx, prior_cy = self.local_center
        prior_r = self.local_radius
        r_margin = 0.15
        r_min = max(10, int(prior_r * (1 - r_margin)))
        r_max = max(r_min + 4, int(prior_r * (1 + r_margin)))

        # Small-range radial search
        best_cx, best_cy, best_r, score, n = self._radial_search(
            rectified, prior_cx, prior_cy, r_min, r_max)

        self._dbg['rectified_score'] = round(score, 3)
        self._dbg['rectified_best_radius'] = int(round(best_r))

        # --- check for escape conditions ---
        force_reacquire = self._check_escape_conditions(
            rectified, best_cx, best_cy, best_r, score)

        if force_reacquire:
            self.ring_state = self.ACQUIRE
            self.acquire_count = 0
            self.locked_valid = False
            self.good_count = 0
            self.bad_count = 0
            self.pending_count = 0
            self._dbg['forced_reacquire_reason'] = force_reacquire
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_REACQUIRE', method='forced_reacquire'))
            return self._make_empty_result()

        # --- normal TRACK accept/reject ---
        if score >= 0.10:
            self._update_local(best_cx, best_cy, best_r)
            self.good_count += 1
            self.bad_count = 0
            self.confidence = min(1.0, self.confidence + 0.1)
            self._project_to_image(H_inv)
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_RECTIFIED_OK', method='track_ok'))
            return self._build_result('rectified_radial')
        else:
            self.bad_count += 1
            self.good_count = 0
            if self.bad_count >= 3:
                self.ring_state = self.PROJECTED_HOLD
                self.projected_hold_count = 0
            self._project_to_image(H_inv)
            self._dbg['projected_hold'] = True
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_PROJECTED_HOLD', method='track_low_score'))
            return self._build_result('rectified_projected_hold')

    def _check_escape_conditions(self, rectified, cx, cy, r, score):
        """Check if we should escape TRACK → ACQUIRE.

        Returns reason string or None.
        """
        # 1. locked inner ring for 3+ frames
        if self.local_radius < self._min_dim * 0.25:
            self._inner_lock_frames += 1
            if self._inner_lock_frames >= 3:
                return 'inner_lock_3frames'
        else:
            self._inner_lock_frames = 0

        # 2. projected hold too long
        if self.bad_count >= 5:
            return 'projected_hold_5frames'

        # 3. outer peak exists beyond locked radius for 2+ frames
        profile = self._radius_profile_search(
            self.rw / 2, self.rh / 2,
            int(self._min_dim * 0.25), int(self._min_dim * 0.50))
        peaks = self._find_peaks(profile)
        if peaks and self.local_radius is not None:
            outer_peaks = [p for p in peaks
                           if p[0] > self.local_radius * 1.3
                           and p[2] > 1.5]
            if outer_peaks:
                self._outer_peak_seen_frames += 1
                if self._outer_peak_seen_frames >= 2:
                    return 'outer_peak_detected_2frames'
            else:
                self._outer_peak_seen_frames = 0

        # 4. locked radius outside expected range
        if (self.local_radius is not None
                and (self.local_radius < self.outer_r_min * 0.8
                     or self.local_radius > self.outer_r_max * 1.2)):
            self._relax_counter += 1
            if self._relax_counter >= 3:
                return 'radius_outside_expected_range'
        else:
            self._relax_counter = 0

        return None

    # ================================================================
    # PROJECTED_HOLD mode
    # ================================================================

    def _do_projected_hold(self, rectified, H_inv):
        """Re-project old local circle.  Max 5 frames then back to ACQUIRE."""
        self.projected_hold_count += 1

        if self.projected_hold_count > 5:
            self.ring_state = self.ACQUIRE
            self.acquire_count = 0
            self.locked_valid = False
            self.pending_count = 0
            self._dbg.update(self._debug_common(rectified, H_inv,
                                                'RINGS_ACQUIRE', method='hold_timeout'))
            return self._make_empty_result()

        # Try a quick search in TRACK range first
        if self.local_center is not None and self.local_radius is not None:
            prior_cx, prior_cy = self.local_center
            prior_r = self.local_radius
            r_min = max(10, int(prior_r * 0.85))
            r_max = max(r_min + 4, int(prior_r * 1.15))
            cx, cy, r, score, n = self._radial_search(
                rectified, prior_cx, prior_cy, r_min, r_max)
            if score >= 0.10:
                self._update_local(cx, cy, r)
                self.ring_state = self.TRACK
                self.good_count = 1
                self.bad_count = 0
                self.projected_hold_count = 0
                self._project_to_image(H_inv)
                self._dbg.update(self._debug_common(rectified, H_inv,
                                                    'RINGS_RECTIFIED_OK', method='hold_recovered'))
                return self._build_result('rectified_radial')

        # Project old local
        self._project_to_image(H_inv)
        self._dbg['projected_hold'] = True
        self._dbg.update(self._debug_common(rectified, H_inv,
                                            'RINGS_PROJECTED_HOLD', method='hold_projected'))
        if self.image_center is not None:
            return self._build_result('rectified_projected_hold')
        return self._make_empty_result()

    # ================================================================
    # Shared helpers
    # ================================================================

    def _prepare_gradient(self, rectified):
        """Pre-compute gradient magnitude and edges for scoring."""
        blurred = cv2.GaussianBlur(rectified, (5, 5), 0)
        self._edges = cv2.Canny(blurred, 50, 150)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        self._grad_norm = grad_mag / (grad_mag.max() + 1e-6)

    def _compute_homography(self, quad):
        """Compute homography: quad (TL,TR,BR,BL) → rectified rectangle."""
        try:
            src = np.array(quad, dtype=np.float32)
            if src.shape != (4, 2):
                return None, None
            dst = np.array([
                [0, 0], [self.rw - 1, 0],
                [self.rw - 1, self.rh - 1], [0, self.rh - 1],
            ], dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            H_inv = cv2.getPerspectiveTransform(dst, src)
            return H, H_inv
        except Exception:
            return None, None

    def _radial_search(self, rectified, prior_cx, prior_cy, r_min, r_max):
        """Small-range gradient radial search (TRACK mode)."""
        h, w = rectified.shape[:2]
        cx_offsets = [-12, -8, -4, 0, 4, 8, 12]
        cy_offsets = [-12, -8, -4, 0, 4, 8, 12]
        r_step = max(2, int((r_max - r_min) / 30))
        r_candidates = list(range(max(10, r_min), r_max, r_step))

        best_score = -1.0
        best_cx = prior_cx
        best_cy = prior_cy
        best_r = (r_min + r_max) // 2
        n_tested = 0

        for dx in cx_offsets:
            for dy in cy_offsets:
                cx = prior_cx + dx
                cy = prior_cy + dy
                if cx < 10 or cx > w - 10 or cy < 10 or cy > h - 10:
                    continue
                for r in r_candidates:
                    if cx - r < 2 or cx + r > w - 2 or cy - r < 2 or cy + r > h - 2:
                        continue
                    score = self._score_circle_gradient(
                        self._grad_norm, self._edges, cx, cy, r)
                    n_tested += 1
                    if score > best_score:
                        best_score = score
                        best_cx = cx
                        best_cy = cy
                        best_r = r

        return best_cx, best_cy, best_r, best_score, n_tested

    def _score_circle_gradient(self, grad_norm, edges, cx, cy, r):
        """Score a circle by gradient/edge response on perimeter."""
        n_samples = max(64, min(192, int(2 * np.pi * r / 2)))
        angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        h, w = grad_norm.shape[:2]
        total = 0.0
        valid = 0

        for dr in (-2, 0, 2):
            xs = np.rint(cx + (r + dr) * cos_a).astype(np.int32)
            ys = np.rint(cy + (r + dr) * sin_a).astype(np.int32)
            mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if np.count_nonzero(mask) < n_samples * 0.5:
                continue
            vals = grad_norm[ys[mask], xs[mask]]
            total += float(np.mean(vals))
            valid += 1

        if valid == 0:
            return 0.0
        return total / valid

    def _accept_lock(self, cx, cy, r):
        """Accept a candidate as locked local circle."""
        self.local_center = (cx, cy)
        self.local_radius = r
        self.locked_valid = True
        self.confidence = min(1.0, self.confidence + 0.15)
        self.good_count = 1
        self.bad_count = 0
        self._inner_lock_frames = 0
        self._outer_peak_seen_frames = 0
        self._relax_counter = 0

    def _update_local(self, cx, cy, r):
        """EMA update in rectified local coordinates."""
        alpha_c = 0.25
        alpha_r = 0.20

        if self.local_center is None:
            self.local_center = (cx, cy)
            self.local_radius = r
            self.locked_valid = True
        else:
            old_cx, old_cy = self.local_center
            new_cx = old_cx * (1 - alpha_c) + cx * alpha_c
            new_cy = old_cy * (1 - alpha_c) + cy * alpha_c
            self.local_center = (new_cx, new_cy)
            self.local_radius = self.local_radius * (1 - alpha_r) + r * alpha_r

    def _project_to_image(self, H_inv):
        """Project rectified circle back to image coordinates (64-point polygon)."""
        if self.local_center is None or self.local_radius is None:
            self.image_center = None
            self.image_radius = None
            self.projected_pts = None
            return

        cx, cy = self.local_center
        r = self.local_radius
        n_pts = 64
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        pts_rect = np.array([
            [cx + r * np.cos(a), cy + r * np.sin(a)] for a in angles
        ], dtype=np.float32).reshape(-1, 1, 2)
        center_rect = np.array([[[cx, cy]]], dtype=np.float32)

        pts_img = cv2.perspectiveTransform(pts_rect, H_inv)
        center_img = cv2.perspectiveTransform(center_rect, H_inv)

        self.projected_pts = pts_img.reshape(-1, 2)
        self.image_center = [float(center_img[0, 0, 0]), float(center_img[0, 0, 1])]
        diffs = self.projected_pts - np.array(self.image_center)
        dists = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
        self.image_radius = float(np.mean(dists))

    def _make_empty_result(self):
        return {
            'found': False, 'center': [0, 0], 'rings': [],
            'mask_area': 0, 'method': 'none', 'score': 0.0,
            'projected_outer_ring_pts': [],
        }

    def _build_result(self, method):
        """Build result dict from current state."""
        if self.image_center is None:
            return self._make_empty_result()
        return {
            'found': True,
            'center': list(self.image_center),
            'rings': [{
                'center': list(self.image_center),
                'radius': int(round(self.image_radius)),
                'source': method,
                'score': self.confidence,
            }],
            'mask_area': 0,
            'method': method,
            'score': round(self.confidence, 3),
            'projected_outer_ring_pts': (
                self.projected_pts.tolist() if self.projected_pts is not None else []),
        }

    def _debug_common(self, rectified, H_inv, status, method=''):
        """Update common debug fields."""
        # Peak info for debug
        outer_peak_r = 0
        inner_peak_r = 0
        best_peaks = []
        if self.local_center is not None:
            profile = self._radius_profile_search(
                self.rw / 2, self.rh / 2,
                int(self._min_dim * 0.18), int(self._min_dim * 0.50))
            peaks = self._find_peaks(profile)
            best_peaks = [(int(round(p[0])), round(p[1], 3), round(p[2], 2))
                          for p in peaks[:6]]
            if peaks:
                outer_peak_r = int(round(peaks[0][0]))
                if len(peaks) > 1:
                    inner_peak_r = int(round(peaks[-1][0]))

        locked_is_outer = (self.local_radius is not None
                           and self.local_radius >= self.outer_r_min)

        return {
            'ring_state': self.ring_state,
            'acquire_mode': self.ring_state == self.ACQUIRE,
            'acquire_peak_count': self._dbg.get('acquire_peak_count', 0),
            'acquire_selected_radius': self._dbg.get('acquire_selected_radius', 0),
            'acquire_selected_score': self._dbg.get('acquire_selected_score', 0),
            'acquire_selected_normalized_peak': self._dbg.get('acquire_selected_normalized_peak', 0),
            'pending_radius': int(round(self.pending_radius)) if self.pending_radius else 0,
            'pending_count': self.pending_count,
            'good_count': self.good_count,
            'bad_count': self.bad_count,
            'forced_reacquire_reason': self._dbg.get('forced_reacquire_reason', ''),
            'radius_profile_best_peaks': best_peaks,
            'outer_peak_radius': outer_peak_r,
            'inner_peak_radius': inner_peak_r,
            'locked_is_outer_likely': locked_is_outer,
            'rectified_size': [self.rw, self.rh],
            'rectified_ring_enabled': self.locked_valid,
            'rectified_score': self._dbg.get('rectified_score', 0),
            'rectified_best_center': self._dbg.get('rectified_best_center', [0, 0]),
            'rectified_best_radius': self._dbg.get('rectified_best_radius', 0),
            'rectified_candidate_count': self._dbg.get('rectified_candidate_count', 0),
            'local_center_u': round(self.local_center[0] / self.rw, 4) if self.local_center else 0,
            'local_center_v': round(self.local_center[1] / self.rh, 4) if self.local_center else 0,
            'local_radius': round(self.local_radius, 1) if self.local_radius else 0,
            'projected_hold': self._dbg.get('projected_hold', False),
            'homography_valid': True,
            'projected_outer_ring_pts_count': (
                len(self.projected_pts) if self.projected_pts is not None else 0),
            'outer_expected_r_min': self.outer_r_min,
            'outer_expected_r_max': self.outer_r_max,
        }

    def get_debug_info(self):
        return self._dbg if self._dbg else self._debug_common(None, None, self.LOST)

    def reset(self):
        """Full reset."""
        self.ring_state = self.LOST
        self.local_center = None
        self.local_radius = None
        self.locked_valid = False
        self.confidence = 0.0
        self.good_count = 0
        self.bad_count = 0
        self.acquire_count = 0
        self.projected_hold_count = 0
        self.pending_center = None
        self.pending_radius = None
        self.pending_score = 0.0
        self.pending_count = 0
        self.image_center = None
        self.image_radius = None
        self.projected_pts = None
        self._H = None
        self._H_inv = None
        self._acquire_relaxed = False
        self._relax_counter = 0
        self._inner_lock_frames = 0
        self._outer_peak_seen_frames = 0
        self._grad_norm = None
        self._edges = None
        self._dbg = {}


class E2025Detector:
    """2025 E-problem vision detector with stabilization.

    Args:
        target_only: If True, only detect border/rings/center (no laser)
        black_threshold: Grayscale threshold for black frame (0-255)
        white_v_min: White paper V minimum (HSV)
        white_s_max: White paper S maximum (HSV)
        roi_shrink: Shrink ratio for ROI inside border (0.0-0.1)
        roi_shrink_inner: Inner shrink to exclude border edges
        line_bg_kernel: Background subtraction kernel size
        hough_dp: HoughCircles dp parameter
        hough_param2: HoughCircles param2
        min_ring_radius_ratio: minRadius = min_dim * ratio
        max_ring_radius_ratio: maxRadius = min_dim * ratio
        center_search_radius: Radius to search for center dot (px)
        ema_alpha: EMA smoothing factor (0.25-0.4)
        fast_mode: Reduce detection frequency for speed
    """

    def __init__(self,
                 target_only=True,
                 black_threshold=80,
                 white_v_min=120,
                 white_s_max=80,
                 roi_shrink=0.03,
                 roi_shrink_inner=0.10,
                 line_bg_kernel=31,
                 hough_dp=1.15,
                 hough_param2=10,
                 min_ring_radius_ratio=0.08,
                 max_ring_radius_ratio=0.45,
                 center_search_radius=30,
                 ema_alpha=0.30,
                 fast_mode=False):
        self.target_only = target_only
        self.black_threshold = black_threshold
        self.white_v_min = white_v_min
        self.white_s_max = white_s_max
        self.roi_shrink = roi_shrink
        self.roi_shrink_inner = roi_shrink_inner
        self.line_bg_kernel = line_bg_kernel
        self.hough_dp = hough_dp
        self.hough_param2 = hough_param2
        self.min_ring_radius_ratio = min_ring_radius_ratio
        self.max_ring_radius_ratio = max_ring_radius_ratio
        self.center_search_radius = center_search_radius
        self.ema_alpha = ema_alpha

        # Morphology kernels
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # CLAHE object (reuse across frames)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Stabilizer
        self.tracker = TargetStabilizer(
            ema_alpha=ema_alpha,
            hold_frames=8,
            consistency_frames=3,
        )

        # V5.3: Rectified ring tracker
        self.ring_tracker = RectifiedRingTracker(rectified_w=400, rectified_h=300)

        # Fast mode state
        self.fast_mode = fast_mode
        self._frame_count = 0
        self._cached_border_candidates = []
        self._cached_rings_result = None

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def detect(self, frame_bgr):
        """Run full detection pipeline with stabilization.

        Returns:
            dict with keys: status, frame_center, target_center,
            black_frame, red_rings, center_dot,
            detect_ms, timing, center_source,
            tracker_state, frame_confidence, rings_confidence,
            rejected_reason, hold_count
        """
        t_total = time.monotonic()
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]
        frame_cx, frame_cy = w / 2.0, h / 2.0

        # Fast mode: skip some detection steps
        do_detect = True
        if self.fast_mode:
            do_detect = (self._frame_count % 3 == 1) or (self.tracker.stable_frame is None)

        # --- Preprocess ---
        t0 = time.monotonic()
        blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        preprocess_ms = (time.monotonic() - t0) * 1000.0

        # --- Step 1: Border detection (multi-candidate) ---
        t0 = time.monotonic()
        if do_detect:
            border_candidates = self.detect_border_candidates(gray, frame_bgr)
            self._cached_border_candidates = border_candidates
        else:
            border_candidates = self._cached_border_candidates
        border_ms = (time.monotonic() - t0) * 1000.0

        # Select best candidate and stabilize
        best_border = self.select_best_border_candidate(border_candidates)
        border_result = self.tracker.update_frame(best_border, w, h)

        # Determine ROI from stabilized border
        roi = None
        if border_result.get('found') and border_result.get('bbox'):
            bx1, by1, bx2, by2 = border_result['bbox']
            bw = bx2 - bx1
            bh = by2 - by1
            sx = int(bw * self.roi_shrink)
            sy = int(bh * self.roi_shrink)
            roi = (max(0, bx1 + sx), max(0, by1 + sy),
                   min(w, bx2 - sx), min(h, by2 - sy))

        # --- Step 2: Concentric rings (V5.3: rectified path primary) ---
        t0 = time.monotonic()
        stable_quad = self.tracker.stable_quad
        if stable_quad is not None and len(stable_quad) == 4:
            # V5.3 primary: detect in rectified coordinates
            rings_result = self.ring_tracker.update(frame_bgr, stable_quad, gray=gray)
            rings_ms = (time.monotonic() - t0) * 1000.0
        else:
            # Fallback: no quad yet, use V5.2 image-space detection
            if do_detect:
                raw_rings = self.detect_concentric_rings(gray, roi)
                if (not raw_rings.get('found')
                        and best_border is not None and best_border.get('found')
                        and best_border.get('score', 0) >= 4.0):
                    raw_bbox = best_border.get('bbox')
                    if raw_bbox:
                        bx1, by1, bx2, by2 = raw_bbox
                        bw2 = bx2 - bx1
                        bh2 = by2 - by1
                        sx2 = int(bw2 * self.roi_shrink)
                        sy2 = int(bh2 * self.roi_shrink)
                        raw_roi = (max(0, bx1 + sx2), max(0, by1 + sy2),
                                   min(w, bx2 - sx2), min(h, by2 - sy2))
                        if raw_roi != roi:
                            raw_rings = self.detect_concentric_rings(gray, raw_roi)
                            if raw_rings.get('found'):
                                raw_rings['method'] = raw_rings.get('method', '') + '_fallback'
                self._cached_rings_result = raw_rings
            else:
                raw_rings = self._cached_rings_result
            rings_ms = (time.monotonic() - t0) * 1000.0

            frame_center_stable = border_result.get('center')
            frame_bbox_stable = border_result.get('bbox')
            rings_result = self.tracker.update_rings(raw_rings, frame_center_stable, frame_bbox_stable)

        # --- Step 3: Center dot ---
        t0 = time.monotonic()
        ref_center = None
        if rings_result.get('found'):
            ref_center = rings_result['center']
        elif border_result.get('found'):
            ref_center = border_result['center']
        dot_result = self.detect_center_dot(gray, roi, ref_center)
        dot_ms = (time.monotonic() - t0) * 1000.0

        # --- Compute target center ---
        target_center, center_source = self.tracker.compute_target_center(
            rings_result.get('center') if rings_result.get('found') else None,
            dot_result.get('center') if dot_result.get('found') else None,
        )

        # --- Status (V5.4: use ring_tracker state when available) ---
        if self.target_only:
            rs = self.ring_tracker.ring_state if hasattr(self, 'ring_tracker') else None
            frame_found = border_result.get('found', False)
            rings_found = rings_result.get('found', False)

            if not frame_found:
                status = 'LOST'
            elif rs == 'ACQUIRE':
                status = 'RINGS_ACQUIRE'
            elif rs == 'TRACK':
                status = 'RINGS_RECTIFIED_OK'
            elif rs == 'PROJECTED_HOLD':
                status = 'RINGS_PROJECTED_HOLD'
            elif rings_found:
                status = 'OK'
            else:
                status = 'FRAME_ONLY'
            err_x, err_y = 0.0, 0.0
            laser_result = {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0],
                            'area': 0.0, 'score': 0.0}
            laser_ms = 0.0
            laser_center = None
        else:
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            t0 = time.monotonic()
            black_mask = self._build_black_mask(gray)
            red_mask = self._build_red_mask(hsv)
            laser_mask = self._build_laser_mask(hsv, red_mask, black_mask)
            laser_result = self.detect_laser_dot(hsv, laser_mask, roi)
            laser_ms = (time.monotonic() - t0) * 1000.0

            laser_center = list(laser_result['center']) if laser_result['found'] else None
            err_x, err_y = 0.0, 0.0
            if target_center and laser_center:
                err_x = laser_center[0] - target_center[0]
                err_y = laser_center[1] - target_center[1]
                status = "OK"
            elif target_center:
                status = "NO_LASER"
            else:
                status = "LOST"

        total_ms = (time.monotonic() - t_total) * 1000.0

        # Build result
        dbg = self.tracker.get_debug_info()
        rdbg = self.ring_tracker.get_debug_info()
        result = {
            'status': status,
            'frame_center': [frame_cx, frame_cy],
            'target_center': target_center,
            'black_frame': border_result,
            'red_rings': rings_result,
            'center_dot': dot_result,
            'center_source': center_source,
            'laser_center': laser_center,
            'detect_ms': round(total_ms, 1),
            'timing': {
                'preprocess_ms': round(preprocess_ms, 1),
                'border_ms': round(border_ms, 1),
                'rings_ms': round(rings_ms, 1),
                'center_dot_ms': round(dot_ms, 1),
                'total_ms': round(total_ms, 1),
            },
            # Debug fields
            'tracker_state': 'active' if self.tracker.stable_frame else 'initializing',
            'frame_confidence': self.tracker.frame_confidence,
            'rings_confidence': self.tracker.rings_confidence,
            'rejected_reason': self.tracker.rejected_reason,
            'hold_count': max(self.tracker.frame_hold_count, self.tracker.rings_hold_count),
            'raw_candidates_count': len(border_candidates),
            'quad_order_fixed': dbg['quad_order_fixed'],
            'quad_alignment_cost': dbg['quad_alignment_cost'],
            'quad_points_before_align': dbg['quad_points_before_align'],
            'quad_points_after_align': dbg['quad_points_after_align'],
            # V5.4 rectified ring debug
            'ring_state': rdbg.get('ring_state', 'LOST'),
            'rectified_ring_enabled': rdbg.get('rectified_ring_enabled', False),
            'rectified_size': rdbg.get('rectified_size', [0, 0]),
            'rectified_score': rdbg.get('rectified_score', 0),
            'rectified_candidate_count': rdbg.get('rectified_candidate_count', 0),
            'rectified_best_center': rdbg.get('rectified_best_center', [0, 0]),
            'rectified_best_radius': rdbg.get('rectified_best_radius', 0),
            'local_center_u': rdbg.get('local_center_u', 0),
            'local_center_v': rdbg.get('local_center_v', 0),
            'local_radius': rdbg.get('local_radius', 0),
            'projected_hold': rdbg.get('projected_hold', False),
            'homography_valid': rdbg.get('homography_valid', False),
            'projected_outer_ring_pts_count': rdbg.get('projected_outer_ring_pts_count', 0),
            'acquire_mode': rdbg.get('acquire_mode', False),
            'acquire_peak_count': rdbg.get('acquire_peak_count', 0),
            'acquire_selected_radius': rdbg.get('acquire_selected_radius', 0),
            'acquire_selected_normalized_peak': rdbg.get('acquire_selected_normalized_peak', 0),
            'pending_radius': rdbg.get('pending_radius', 0),
            'pending_count': rdbg.get('pending_count', 0),
            'good_count': rdbg.get('good_count', 0),
            'bad_count': rdbg.get('bad_count', 0),
            'forced_reacquire_reason': rdbg.get('forced_reacquire_reason', ''),
            'radius_profile_best_peaks': rdbg.get('radius_profile_best_peaks', []),
            'outer_peak_radius': rdbg.get('outer_peak_radius', 0),
            'inner_peak_radius': rdbg.get('inner_peak_radius', 0),
            'locked_is_outer_likely': rdbg.get('locked_is_outer_likely', False),
            'outer_expected_r_min': rdbg.get('outer_expected_r_min', 0),
            'outer_expected_r_max': rdbg.get('outer_expected_r_max', 0),
        }

        if not self.target_only:
            result['laser_dot'] = laser_result
            result['err_x'] = round(err_x, 1)
            result['err_y'] = round(err_y, 1)
            result['timing']['laser_dot_ms'] = round(laser_ms, 1)

        return result

    # ------------------------------------------------------------------
    # Mask builders
    # ------------------------------------------------------------------

    def _build_red_mask(self, hsv):
        """Build red HSV mask (dual hue range)."""
        m1 = cv2.inRange(hsv, np.array([0, 30, 50]), np.array([15, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 30, 50]), np.array([180, 255, 255]))
        return cv2.bitwise_or(m1, m2)

    def _build_white_mask(self, hsv):
        """Build white paper mask (high V, low S)."""
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]
        v_ok = cv2.threshold(v_channel, self.white_v_min, 255, cv2.THRESH_BINARY)[1]
        s_ok = cv2.threshold(s_channel, self.white_s_max, 255, cv2.THRESH_BINARY_INV)[1]
        return cv2.bitwise_and(v_ok, s_ok)

    def _build_black_mask(self, gray):
        """Build black region mask."""
        return cv2.threshold(gray, self.black_threshold, 255, cv2.THRESH_BINARY_INV)[1]

    def _build_laser_mask(self, hsv, red_mask, black_mask):
        """Build laser dot mask."""
        color_mask = cv2.inRange(hsv, np.array([115, 40, 80]), np.array([165, 255, 255]))
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]
        bright_raw = cv2.threshold(v_channel, 220, 255, cv2.THRESH_BINARY)[1]
        sat_ok = cv2.threshold(s_channel, 20, 255, cv2.THRESH_BINARY)[1]
        bright_mask = cv2.bitwise_and(bright_raw, sat_ok)
        combined = cv2.bitwise_or(color_mask, bright_mask)
        combined = cv2.bitwise_and(combined, cv2.bitwise_not(red_mask))
        combined = cv2.bitwise_and(combined, cv2.bitwise_not(black_mask))
        return combined

    # ------------------------------------------------------------------
    # Step 1: Border detection (multi-candidate with scoring)
    # ------------------------------------------------------------------

    def detect_border_candidates(self, gray, frame_bgr):
        """Detect multiple border candidates with scoring.

        Returns:
            list of dicts: {bbox, center, corners, area, aspect, score, contour}
        """
        h, w = gray.shape[:2]
        img_area = h * w

        blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        white_mask = self._build_white_mask(hsv)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, self._k5)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._k5)

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        prev_center = self.tracker.stable_frame_center
        prev_area = self.tracker.stable_frame_area

        for c in contours:
            area = cv2.contourArea(c)
            if area < img_area * 0.02:
                continue
            x, y, rw, rh = cv2.boundingRect(c)
            if rw == 0 or rh == 0:
                continue
            if rw > w * 0.92 and rh > h * 0.92:
                continue
            if x < 3 and y < 3 and rw > w * 0.9 and rh > h * 0.9:
                continue

            aspect = max(rw, rh) / min(rw, rh)
            if aspect > 2.5:
                continue

            # Compute score
            score = self._score_border_candidate(
                c, area, x, y, rw, rh, aspect, w, h,
                prev_center, prev_area)

            # Get corners
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                corners = approx.reshape(4, 2).tolist()
            else:
                corners = [[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]]

            cx = float(np.mean([pt[0] for pt in corners]))
            cy = float(np.mean([pt[1] for pt in corners]))

            candidates.append({
                'found': True,
                'bbox': [x, y, x + rw, y + rh],
                'center': [cx, cy],
                'corners': corners,
                'area': float(area),
                'aspect': aspect,
                'score': score,
                'method': 'white_inner',
            })

        # Sort by score descending
        candidates.sort(key=lambda c: c['score'], reverse=True)
        return candidates[:5]  # Top 5 candidates

    def _score_border_candidate(self, contour, area, x, y, rw, rh, aspect,
                                 img_w, img_h, prev_center, prev_area):
        """Score a border candidate. Higher = better.  V5.1

        V5.1 changes:
        - Shape quality (area, aspect, convexity, angles) weighted HIGH
        - Proximity to previous center weighted MEDIUM (not dominant)
        - Area similarity to previous weighted MEDIUM
        - No single factor is a veto — movement is normal
        """
        score = 0.0

        # 1. Area ratio (prefer 5%-50% of image) — HIGH weight
        area_ratio = area / (img_w * img_h)
        if 0.05 < area_ratio < 0.50:
            score += 3.0
        elif 0.03 < area_ratio < 0.70:
            score += 1.5

        # 2. Aspect ratio (prefer 1.2-1.8 for A4 portrait) — HIGH weight
        if 1.2 < aspect < 1.8:
            score += 3.0
        elif 1.0 < aspect < 2.0:
            score += 1.5

        # 3. Convexity — HIGH weight
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            convexity = area / hull_area
            if convexity > 0.85:
                score += 2.0
            elif convexity > 0.70:
                score += 1.0

        # 4. Corner angles (prefer ~90 degrees) — HIGH weight
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            angles = self._compute_corner_angles(approx.reshape(4, 2))
            angle_score = sum(1 for a in angles if 70 < a < 110) * 0.7
            score += angle_score

        # 5. Proximity to previous center — MEDIUM weight (V5.1: reduced from 3.0)
        cx = x + rw / 2
        cy = y + rh / 2
        if prev_center is not None:
            dist = float(np.hypot(cx - prev_center[0], cy - prev_center[1]))
            max_dist = max(img_w, img_h) * 0.4
            proximity = max(0, 1.0 - dist / max_dist)
            score += proximity * 1.5  # V5.1: medium preference, not dominant

        # 6. Area similarity to previous — MEDIUM weight
        if prev_area is not None and prev_area > 0:
            area_sim = area / prev_area
            if 0.7 < area_sim < 1.4:
                score += 2.0
            elif 0.5 < area_sim < 2.0:
                score += 1.0

        return score

    def _compute_corner_angles(self, corners):
        """Compute angles at each corner of a quadrilateral."""
        angles = []
        n = len(corners)
        for i in range(n):
            p0 = np.array(corners[i])
            p1 = np.array(corners[(i - 1) % n])
            p2 = np.array(corners[(i + 1) % n])
            v1 = p1 - p0
            v2 = p2 - p0
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
            angles.append(angle)
        return angles

    def select_best_border_candidate(self, candidates):
        """Select the best border candidate from scored list."""
        if not candidates:
            return None
        return candidates[0]  # Already sorted by score

    # ------------------------------------------------------------------
    # Step 2: Concentric rings detection
    # ------------------------------------------------------------------

    def detect_concentric_rings(self, gray, roi=None):
        """Detect concentric circle lines using gray-level processing.

        Returns:
            dict: found, center, rings, method, mask_area, score
        """
        h, w = gray.shape[:2]

        # Determine inner ROI
        if roi is not None:
            x1, y1, x2, y2 = roi
            roi_w = x2 - x1
            roi_h = y2 - y1
            inner_sx = int(roi_w * self.roi_shrink_inner)
            inner_sy = int(roi_h * self.roi_shrink_inner)
            ix1 = max(0, x1 + inner_sx)
            iy1 = max(0, y1 + inner_sy)
            ix2 = min(w, x2 - inner_sx)
            iy2 = min(h, y2 - inner_sy)
        else:
            ix1, iy1, ix2, iy2 = 0, 0, w, h

        ox, oy = ix1, iy1
        gray_roi = gray[iy1:iy2, ix1:ix2]
        rh, rw = gray_roi.shape[:2]

        if rh < 40 or rw < 40:
            return {'found': False, 'center': [0, 0], 'rings': [],
                    'mask_area': 0, 'method': 'none', 'score': 0.0}

        min_dim = min(rh, rw)
        min_r = max(8, int(min_dim * self.min_ring_radius_ratio))
        max_r = max(min_r + 4, int(min_dim * self.max_ring_radius_ratio))

        # Gray line enhancement
        enhanced = self._clahe.apply(gray_roi)
        bg_k = self.line_bg_kernel
        background = cv2.GaussianBlur(gray_roi, (bg_k, bg_k), 0)
        line_dark = cv2.subtract(background, enhanced)
        _, dark_line_mask = cv2.threshold(line_dark, 0, 255,
                                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_line_mask = cv2.morphologyEx(dark_line_mask, cv2.MORPH_OPEN, self._k3)

        mask_area = int(cv2.countNonZero(dark_line_mask))
        if mask_area < 20:
            return {'found': False, 'center': [0, 0], 'rings': [],
                    'mask_area': mask_area, 'method': 'none', 'score': 0.0}

        # HoughCircles on scaled image
        scale = 1.0
        max_dim = max(rh, rw)
        target_size = 380
        if max_dim > target_size:
            scale = target_size / float(max_dim)
            hough_input = cv2.resize(dark_line_mask, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA)
        else:
            hough_input = dark_line_mask.copy()

        hough_input = cv2.GaussianBlur(hough_input, (3, 3), 0)

        circles = cv2.HoughCircles(
            hough_input, cv2.HOUGH_GRADIENT,
            dp=self.hough_dp,
            minDist=max(10, int(min_r * scale * 0.6)),
            param1=80,
            param2=self.hough_param2,
            minRadius=max(4, int(min_r * scale)),
            maxRadius=max(6, int(max_r * scale)))

        candidates = []
        if circles is not None:
            inv_scale = 1.0 / scale
            for cx_s, cy_s, r_s in np.round(circles[0]).astype(int):
                cx = float(cx_s * inv_scale)
                cy = float(cy_s * inv_scale)
                r = float(r_s * inv_scale)
                if not (min_r <= r <= max_r):
                    continue
                cx_ratio = cx / rw
                cy_ratio = cy / rh
                if cx_ratio < 0.15 or cx_ratio > 0.85 or cy_ratio < 0.15 or cy_ratio > 0.85:
                    continue
                support = self._circle_support_ratio(dark_line_mask, cx, cy, r)
                if support < 0.12:
                    continue
                candidates.append({
                    'center': [cx + ox, cy + oy],
                    'radius': int(round(r)),
                    'source': 'gray_line_hough',
                    'score': float(support),
                })

        # Fallback: HoughCircles on enhanced gray
        if len(candidates) < 2:
            gray_scale = 1.0
            if max_dim > target_size:
                gray_scale = target_size / float(max_dim)
                gray_small = cv2.resize(enhanced, None, fx=gray_scale, fy=gray_scale,
                                        interpolation=cv2.INTER_AREA)
            else:
                gray_small = enhanced.copy()

            gray_circles = cv2.HoughCircles(
                gray_small, cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(10, int(min_r * gray_scale * 0.6)),
                param1=90,
                param2=15,
                minRadius=max(4, int(min_r * gray_scale)),
                maxRadius=max(6, int(max_r * gray_scale)))

            if gray_circles is not None:
                inv_gs = 1.0 / gray_scale
                for cx_s, cy_s, r_s in np.round(gray_circles[0]).astype(int):
                    cx = float(cx_s * inv_gs)
                    cy = float(cy_s * inv_gs)
                    r = float(r_s * inv_gs)
                    if not (min_r <= r <= max_r):
                        continue
                    cx_ratio = cx / rw
                    cy_ratio = cy / rh
                    if cx_ratio < 0.15 or cx_ratio > 0.85 or cy_ratio < 0.15 or cy_ratio > 0.85:
                        continue
                    support = self._circle_support_ratio(dark_line_mask, cx, cy, r)
                    if support < 0.08:
                        continue
                    candidates.append({
                        'center': [cx + ox, cy + oy],
                        'radius': int(round(r)),
                        'source': 'gray_enhanced_hough',
                        'score': float(support),
                    })

        # Cluster candidates
        center, rings, score = self._cluster_ring_candidates(candidates)
        method = 'none'
        if center is not None:
            method = rings[0].get('source', 'gray_hough') if rings else 'gray_hough'

        if center is None:
            return {'found': False, 'center': [0, 0], 'rings': [],
                    'mask_area': mask_area, 'method': 'none', 'score': 0.0}

        return {
            'found': True,
            'center': center,
            'rings': rings,
            'mask_area': mask_area,
            'method': method,
            'score': round(float(score), 3),
        }

    def _circle_support_ratio(self, mask, cx, cy, radius):
        """Check circle perimeter support ratio."""
        h, w = mask.shape[:2]
        if radius <= 2 or cx < 0 or cy < 0 or cx >= w or cy >= h:
            return 0.0
        samples = max(48, min(192, int(2 * np.pi * radius / 3)))
        angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
        xs = np.rint(cx + radius * np.cos(angles)).astype(np.int32)
        ys = np.rint(cy + radius * np.sin(angles)).astype(np.int32)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        ok_count = int(np.count_nonzero(ok))
        if ok_count < samples * 0.55:
            return 0.0
        return float(np.count_nonzero(mask[ys[ok], xs[ok]]) / ok_count)

    def _cluster_ring_candidates(self, candidates):
        """Cluster ring candidates by center proximity and radius similarity.  V5.2

        V5.2: tighter clustering — center < 12px AND radius < 10%.
        """
        if not candidates:
            return None, [], 0.0

        candidates = sorted(candidates, key=lambda c: c.get('score', 0.0), reverse=True)[:24]
        best_group = []
        best_score = -1.0

        for seed in candidates:
            sx, sy = seed['center']
            sr = seed['radius']
            group = []
            for cand in candidates:
                cx, cy = cand['center']
                center_dist = float(np.hypot(cx - sx, cy - sy))
                # V5.2: tighter — center < 12px AND radius within 10%
                radius_diff_ratio = abs(cand['radius'] - sr) / max(sr, 1)
                if center_dist <= 12.0 and radius_diff_ratio < 0.10:
                    group.append(cand)

            group_radii = sorted({int(round(g['radius'] / 4.0) * 4) for g in group})
            score = sum(g.get('score', 0.0) for g in group) + len(group_radii) * 0.35

            if score > best_score:
                best_score = score
                best_group = group

        if not best_group:
            return None, [], 0.0

        weights = np.array([max(0.05, g.get('score', 0.0)) for g in best_group],
                           dtype=np.float32)
        centers = np.array([g['center'] for g in best_group], dtype=np.float32)
        center = np.average(centers, axis=0, weights=weights).tolist()

        dedup = {}
        for ring in best_group:
            r_key = int(round(ring['radius'] / 4.0) * 4)
            if r_key not in dedup or ring.get('score', 0.0) > dedup[r_key].get('score', 0.0):
                dedup[r_key] = ring
        rings = sorted(dedup.values(), key=lambda r: r['radius'])

        score = float(np.mean([r.get('score', 0.0) for r in rings]))
        score += min(0.4, 0.08 * max(0, len(rings) - 1))
        return center, rings, min(score, 1.0)

    # ------------------------------------------------------------------
    # Step 3: Center dot detection
    # ------------------------------------------------------------------

    def detect_center_dot(self, gray, roi=None, reference_center=None):
        """Detect dark center dot near reference center."""
        h, w = gray.shape[:2]

        if reference_center is None:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0], 'area': 0.0}

        rcx, rcy = reference_center
        sr = self.center_search_radius
        x1 = max(0, int(rcx - sr))
        y1 = max(0, int(rcy - sr))
        x2 = min(w, int(rcx + sr))
        y2 = min(h, int(rcy + sr))

        if x2 - x1 < 10 or y2 - y1 < 10:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0], 'area': 0.0}

        search_roi = gray[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(search_roi, (5, 5), 0)
        _, dark_mask = cv2.threshold(blurred, 0, 255,
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, self._k3)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            dark_mask, connectivity=8)

        candidates = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 3 or area > 500:
                continue
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            if bw > 40 or bh > 40:
                continue
            bx = stats[i, cv2.CC_STAT_LEFT]
            by = stats[i, cv2.CC_STAT_TOP]
            roi_blob = dark_mask[by:by+bh, bx:bx+bw]
            contours, _ = cv2.findContours(roi_blob, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            peri = cv2.arcLength(contours[0], True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.2:
                continue

            ccx = centroids[i][0] + x1
            ccy = centroids[i][1] + y1
            dist = float(np.hypot(ccx - rcx, ccy - rcy))
            if dist > sr * 0.8:
                continue

            candidates.append({
                'center': [ccx, ccy],
                'bbox': [bx + x1, by + y1, bx + bw + x1, by + bh + y1],
                'area': float(area),
                'circularity': circularity,
                'dist_to_ref': dist,
            })

        if not candidates:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0], 'area': 0.0}

        candidates.sort(key=lambda c: c['dist_to_ref'])
        best = candidates[0]

        if best['dist_to_ref'] > 15:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0], 'area': 0.0}

        return {
            'found': True,
            'center': best['center'],
            'bbox': best['bbox'],
            'area': best['area'],
        }

    # ------------------------------------------------------------------
    # Step 4: Laser dot (only used when target_only=False)
    # ------------------------------------------------------------------

    def detect_laser_dot(self, hsv, laser_mask, roi=None):
        """Detect blue-purple laser dot."""
        ox, oy = 0, 0
        mask = laser_mask
        if roi is not None:
            x1, y1, x2, y2 = roi
            ox, oy = x1, y1
            mask = laser_mask[y1:y2, x1:x2]

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k3)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0],
                    'area': 0.0, 'score': 0.0}

        v_ch = hsv[:, :, 2]
        s_ch = hsv[:, :, 1]
        if roi is not None:
            x1, y1, x2, y2 = roi
            v_ch = v_ch[y1:y2, x1:x2]
            s_ch = s_ch[y1:y2, x1:x2]

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 1 or area > 500:
                continue
            peri = cv2.arcLength(c, True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.2:
                continue
            x, y, rw, rh = cv2.boundingRect(c)
            if rw > 60 or rh > 60:
                continue

            M = cv2.moments(c)
            if M['m00'] == 0:
                continue
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])

            contour_mask = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(contour_mask, [c], -1, 255, -1)
            bright_mean = float(cv2.mean(v_ch, contour_mask)[0])
            sat_mean = float(cv2.mean(s_ch, contour_mask)[0])

            area_penalty = max(0, area - 50) * 0.5
            score = bright_mean * 2 + sat_mean - area_penalty

            candidates.append({
                'center': [cx + ox, cy + oy],
                'bbox': [x + ox, y + oy, x + rw + ox, y + rh + oy],
                'area': float(area),
                'score': score,
            })

        if not candidates:
            return {'found': False, 'center': [0, 0], 'bbox': [0, 0, 0, 0],
                    'area': 0.0, 'score': 0.0}

        candidates.sort(key=lambda c: c['score'], reverse=True)
        best = candidates[0]
        return {
            'found': True,
            'center': best['center'],
            'bbox': best['bbox'],
            'area': best['area'],
            'score': round(best['score'], 1),
        }

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_overlay(self, frame, result):
        """Draw detection results on frame."""
        vis = frame.copy()
        h, w = vis.shape[:2]

        if self.target_only:
            return self._draw_target_only(vis, result, h, w)
        else:
            return self._draw_full_e2025(vis, result, h, w)

    def _draw_target_only(self, vis, result, h, w):
        """Draw target-only overlay."""
        # Border
        bf = result.get('black_frame', {})
        if bf.get('found'):
            corners = bf.get('corners', [])
            if len(corners) >= 4:
                pts = np.array(corners, dtype=np.int32)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
                lx = int(corners[0][0])
                ly = int(corners[0][1]) - 8
                cv2.putText(vis, "FRAME", (lx, max(15, ly)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Rings — V5.3: draw projected polygon if available
        rr = result.get('red_rings', {})
        if rr.get('found'):
            proj_pts = rr.get('projected_outer_ring_pts', [])
            if proj_pts and len(proj_pts) >= 8:
                # V5.3: draw projected ring as polygon (stable, no jitter)
                pts_arr = np.array(proj_pts, dtype=np.int32)
                cv2.polylines(vis, [pts_arr], True, (0, 0, 255), 2)
            else:
                # Fallback: draw circles from rings list
                rings_list = rr.get('rings', [])
                rings_sorted = sorted(rings_list, key=lambda r: r.get('radius', 0))
                for idx, ring in enumerate(rings_sorted):
                    rc = ring.get('center', rr.get('center', [0, 0]))
                    r = int(ring.get('radius', 0))
                    if r > 2:
                        color = (0, 0, 255) if idx % 2 == 0 else (0, 165, 255)
                        cv2.circle(vis, (int(rc[0]), int(rc[1])), r, color, 2)

            # Rings center (yellow cross)
            rc = rr.get('center', [0, 0])
            cv2.drawMarker(vis, (int(rc[0]), int(rc[1])), (0, 255, 255),
                           cv2.MARKER_CROSS, 22, 2)

        # Target center (red cross)
        tc = result.get('target_center')
        if tc:
            cx, cy = int(tc[0]), int(tc[1])
            cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

        # Status text
        status = result.get('status', 'N/A')
        method = result.get('red_rings', {}).get('method', 'none')
        detect_ms = result.get('detect_ms', 0)
        frame_conf = result.get('frame_confidence', 0)
        rings_conf = result.get('rings_confidence', 0)

        color = (0, 255, 0) if status == 'OK' else (0, 165, 255) if 'HOLD' in status else (0, 0, 255)
        info = [
            f"Status: {status}",
            f"method: {method}",
            f"detect_ms: {detect_ms:.1f}",
            f"conf: F={frame_conf:.2f} R={rings_conf:.2f}",
        ]
        for i, line in enumerate(info):
            cv2.putText(vis, line, (10, 20 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        return vis

    def _draw_full_e2025(self, vis, result, h, w):
        """Draw full E2025 overlay."""
        cv2.drawMarker(vis, (w // 2, h // 2), (200, 200, 200),
                        cv2.MARKER_CROSS, 30, 1)

        bf = result.get('black_frame', {})
        if bf.get('found'):
            corners = bf.get('corners', [])
            if len(corners) >= 4:
                pts = np.array(corners, dtype=np.int32)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
                for pt in corners:
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (0, 255, 0), -1)
                lx = int(corners[0][0])
                ly = int(corners[0][1]) - 10
                cv2.putText(vis, "BORDER", (lx, max(15, ly)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        rr = result.get('red_rings', {})
        ring_colors = [
            (0, 0, 255), (0, 165, 255), (0, 255, 255), (255, 255, 0),
            (255, 0, 0), (255, 0, 255), (128, 0, 255), (0, 255, 128),
        ]
        if rr.get('found'):
            proj_pts = rr.get('projected_outer_ring_pts', [])
            if proj_pts and len(proj_pts) >= 8:
                # V5.3: draw projected ring polygon
                pts_arr = np.array(proj_pts, dtype=np.int32)
                cv2.polylines(vis, [pts_arr], True, (0, 0, 255), 2)
            else:
                # Fallback: draw circles
                rings_list = rr.get('rings', [])
                rings_sorted = sorted(rings_list, key=lambda r: r.get('radius', 0), reverse=True)
                for idx, ring in enumerate(rings_sorted):
                    rc = ring.get('center', [0, 0])
                    r = int(ring.get('radius', 0))
                    if r > 2:
                        color = ring_colors[idx % len(ring_colors)]
                        cv2.circle(vis, (int(rc[0]), int(rc[1])), r, color, 2)
                        rlabel = f"R{idx+1}={r}"
                        lx = int(rc[0]) + r + 5
                        ly = int(rc[1]) - 5
                        cv2.putText(vis, rlabel, (lx, ly),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            cx, cy = int(rr['center'][0]), int(rr['center'][1])
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
            cv2.circle(vis, (cx, cy), 8, (0, 0, 255), 2)
            cv2.putText(vis, "CENTER", (cx + 12, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cd = result.get('center_dot', {})
        if cd.get('found'):
            cx, cy = int(cd['center'][0]), int(cd['center'][1])
            cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
            cv2.circle(vis, (cx, cy), 8, (0, 0, 255), 2)

        ld = result.get('laser_dot', {})
        if ld.get('found'):
            cx, cy = int(ld['center'][0]), int(ld['center'][1])
            cv2.circle(vis, (cx, cy), 10, (255, 0, 255), 2)
            cv2.putText(vis, "LASER", (cx + 12, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        tc = result.get('target_center')
        if tc:
            cv2.drawMarker(vis, (int(tc[0]), int(tc[1])),
                            (0, 255, 255), cv2.MARKER_CROSS, 20, 2)

        tc = result.get('target_center')
        lc = result.get('laser_center')
        if tc and lc:
            cv2.arrowedLine(vis, (int(tc[0]), int(tc[1])),
                            (int(lc[0]), int(lc[1])), (0, 255, 0), 2, tipLength=0.3)

        status = result.get('status', 'N/A')
        color = (0, 255, 0) if status == 'OK' else (0, 165, 255) if 'HOLD' in status else (0, 0, 255)
        info = [
            f"Status: {status}",
            f"err_x={result.get('err_x', 0):.1f} err_y={result.get('err_y', 0):.1f}",
            f"detect_ms={result.get('detect_ms', 0):.1f}",
            f"rings_method={rr.get('method', 'none')} rings={len(rr.get('rings', []))}",
        ]
        for i, line in enumerate(info):
            cv2.putText(vis, line, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return vis

    def get_mask(self, frame_bgr, mask_type='gray'):
        """Return a mask for visualization."""
        blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        if mask_type == 'gray':
            enhanced = self._clahe.apply(gray)
            bg_k = self.line_bg_kernel
            background = cv2.GaussianBlur(gray, (bg_k, bg_k), 0)
            line_dark = cv2.subtract(background, enhanced)
            _, mask = cv2.threshold(line_dark, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return mask
        if mask_type == 'white':
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            return self._build_white_mask(hsv)
        if mask_type == 'black':
            return self._build_black_mask(gray)
        if mask_type == 'red':
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            return self._build_red_mask(hsv)
        return np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
