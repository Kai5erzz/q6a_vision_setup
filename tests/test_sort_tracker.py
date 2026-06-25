#!/usr/bin/env python3
"""Tests for SortTracker.

Usage:
    python3 tests/test_sort_tracker.py
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from vision_framework.tracking import SortTracker


def test_basic_tracking():
    """Track a single object moving linearly."""
    tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.3, ema_alpha=0.5)
    cx, cy = 100.0, 100.0
    for i in range(20):
        cx += 5  # move right
        det = [(cx - 10, cy - 10, cx + 10, cy + 10, 0.9, 0)]
        tracks = tracker.update(det)
        assert len(tracks) >= 1, f"Frame {i}: no tracks"
        best = tracker.best_track()
        assert best is not None
        assert best.class_id == 0

    # Smooth center should be close to final position
    best = tracker.best_track()
    sx, sy = best.smooth_center
    assert abs(sx - cx) < 20, f"Smooth cx {sx} too far from {cx}"
    assert abs(sy - cy) < 20, f"Smooth cy {sy} too far from {cy}"
    assert best.track_id == 1  # single track
    print(f"[PASS] test_basic_tracking (id={best.track_id}, smooth=({sx:.1f},{sy:.1f}))")


def test_track_id_stability():
    """Track ID remains stable across frames."""
    tracker = SortTracker(max_age=5, min_hits=1)
    ids = []
    for i in range(30):
        det = [(50 + i * 2, 50, 70 + i * 2, 70, 0.95, 0)]
        tracks = tracker.update(det)
        if tracks:
            ids.append(tracks[0].track_id)
    # Should be same ID throughout
    assert len(set(ids)) == 1, f"Multiple IDs: {set(ids)}"
    print(f"[PASS] test_track_id_stability (id={ids[0]})")


def test_object_disappear_reappear():
    """Object disappears for a few frames, then reappears."""
    tracker = SortTracker(max_age=5, min_hits=1)
    # Present for 10 frames
    for i in range(10):
        tracker.update([(100, 100, 120, 120, 0.9, 0)])
    assert tracker.active_tracks == 1

    # Disappear for 3 frames (< max_age)
    for i in range(3):
        tracker.update([])
    # Track should still exist (not yet expired)
    assert any(t.time_since_update <= 3 for t in tracker._tracks)

    # Reappear nearby
    tracks = tracker.update([(102, 101, 122, 121, 0.9, 0)])
    assert len(tracks) >= 1, "Track not recovered after reappearance"
    print(f"[PASS] test_object_disappear_reappear (recovered id={tracks[0].track_id})")


def test_object_disappear_permanently():
    """Object disappears permanently; track should expire."""
    tracker = SortTracker(max_age=3, min_hits=1)
    for i in range(5):
        tracker.update([(100, 100, 120, 120, 0.9, 0)])

    # Disappear for more than max_age
    for i in range(5):
        tracker.update([])

    assert tracker.active_tracks == 0
    assert len(tracker._tracks) == 0
    print("[PASS] test_object_disappear_permanently")


def test_multiple_objects():
    """Track multiple objects simultaneously."""
    tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.2)
    for i in range(15):
        dets = [
            (50 + i, 50, 70 + i, 70, 0.9, 0),   # object A moving right
            (200, 200 + i, 220, 220 + i, 0.8, 1),  # object B moving down
        ]
        tracks = tracker.update(dets)

    assert tracker.total_tracks >= 2
    active = [t for t in tracks if t.is_confirmed]
    assert len(active) >= 2
    print(f"[PASS] test_multiple_objects ({len(active)} active, {tracker.total_tracks} total)")


def test_smooth_output():
    """EMA-smoothed center reduces jitter."""
    import math
    tracker = SortTracker(max_age=5, min_hits=1, ema_alpha=0.3)
    raw_cx = []
    smooth_cx = []
    for i in range(50):
        # Simulate noisy detection: true position 200 + noise
        cx = 200 + 10 * math.sin(i * 0.3) + (i % 3 - 1) * 5
        det = [(cx - 10, 100, cx + 10, 120, 0.9, 0)]
        tracks = tracker.update(det)
        raw_cx.append(cx)
        if tracks:
            smooth_cx.append(tracks[0].smooth_center[0])

    # Smooth output should have lower variance than raw
    raw_var = sum((x - 200) ** 2 for x in raw_cx) / len(raw_cx)
    smooth_var = sum((x - 200) ** 2 for x in smooth_cx) / len(smooth_cx)
    assert smooth_var < raw_var, f"Smoothing didn't reduce variance: {smooth_var} >= {raw_var}"
    reduction = (1 - smooth_var / raw_var) * 100
    print(f"[PASS] test_smooth_output (variance reduced {reduction:.0f}%)")


def test_no_detections():
    """Empty detection list doesn't crash."""
    tracker = SortTracker()
    tracks = tracker.update([])
    assert tracks == []
    assert tracker.best_track() is None
    print("[PASS] test_no_detections")


def main():
    print("=" * 60)
    print("SortTracker Tests")
    print("=" * 60)
    tests = [
        test_basic_tracking,
        test_track_id_stability,
        test_object_disappear_reappear,
        test_object_disappear_permanently,
        test_multiple_objects,
        test_smooth_output,
        test_no_detections,
    ]
    passed = failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"[FAIL] {test.__name__}: {e}")
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
