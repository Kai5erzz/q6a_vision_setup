"""TargetStabilizer: temporal smoothing and anti-jitter for E2025.

Extracted from e2025_raw.py for modularity.
"""

import cv2
import numpy as np
from collections import deque

from .e2025_geometry import order_quad_points, align_quad_to_previous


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


