"""E2025 Detector - 2025 E-problem vision detector (refactored).

Original monolithic file split into:
  - e2025_geometry.py: quad ordering and alignment helpers
  - e2025_stabilizer.py: TargetStabilizer (temporal smoothing)
  - e2025_ring_tracker.py: RectifiedRingTracker (ring detection)
  - e2025_raw.py (this file): E2025Detector main pipeline

All public API remains unchanged.
"""

import cv2
import numpy as np
import time

from .e2025_geometry import order_quad_points, align_quad_to_previous
from .e2025_stabilizer import TargetStabilizer
from .e2025_ring_tracker import RectifiedRingTracker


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
