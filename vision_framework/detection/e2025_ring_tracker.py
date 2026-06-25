"""RectifiedRingTracker: ring detection in perspective-corrected space.

Extracted from e2025_raw.py for modularity.
"""

import cv2
import numpy as np
import time
import math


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


