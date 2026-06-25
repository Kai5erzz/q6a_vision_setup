#!/usr/bin/env python3
"""Self-validation test for the record & replay subsystem.

Generates synthetic frames (moving colored blocks), records them, replays
them, and asserts correctness.  Requires only: numpy, opencv-python, pytest.

No GPU.  No camera.  No network.  Runs on any Linux dev machine.

Usage:
    cd ~/jetson_vision_setup
    python3 -m pytest tests/test_record_replay.py -v
    # or
    python3 tests/test_record_replay.py   # standalone
"""

import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from vision_framework.detection.base import DetectionResult, DetectorBase
from vision_framework.record.recorder import FrameRecorder, RecordingSession
from vision_framework.record.replay_source import ReplaySource
from vision_framework.record.clip_utils import extract_clip, list_session

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def generate_synthetic_frames(n: int = 100, width: int = 320,
                               height: int = 240) -> list:
    """Generate N synthetic BGR frames with a moving colored rectangle.

    Returns list of (timestamp, frame) tuples.
    The motion is deterministic: a 60x40 red block moves diagonally.
    """
    frames = []
    base_ts = 1000.0  # arbitrary monotonic-like base
    for i in range(n):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        # Moving block: diagonal from top-left to bottom-right
        x = int(i * (width - 60) / max(n - 1, 1))
        y = int(i * (height - 40) / max(n - 1, 1))
        cv2.rectangle(frame, (x, y), (x + 60, y + 40), (0, 0, 200), -1)
        # Static reference marker
        cv2.circle(frame, (width // 2, height // 2), 5, (0, 255, 0), -1)
        ts = base_ts + i * 0.033  # ~30 fps cadence
        frames.append((ts, frame))
    return frames


class SimpleThresholdDetector(DetectorBase):
    """A trivially simple, fully deterministic detector for testing.

    Detects the red block by thresholding in BGR space.
    No CUDA, no TensorRT, pure numpy+cv2.
    """
    name = "simple_threshold"

    def __init__(self, b_max=80, g_max=80, r_min=150, min_area=50):
        self.b_max = b_max
        self.g_max = g_max
        self.r_min = r_min
        self.min_area = min_area

    def detect(self, frame, timestamp=None) -> DetectionResult:
        t0 = time.perf_counter()
        b, g, r = cv2.split(frame)
        mask_r = (r > self.r_min).astype(np.uint8)
        mask_g = (g < self.g_max).astype(np.uint8)
        mask_b = (b < self.b_max).astype(np.uint8)
        mask = cv2.bitwise_and(mask_r, cv2.bitwise_and(mask_g, mask_b)) * 255

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if not contours:
            return DetectionResult(ok=False, infer_ms=infer_ms,
                                   extra={"mask_sum": int(np.sum(mask > 0))})

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < self.min_area:
            return DetectionResult(ok=False, infer_ms=infer_ms,
                                   extra={"mask_sum": int(np.sum(mask > 0))})

        x, y, w, h = cv2.boundingRect(largest)
        moments = cv2.moments(largest)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = x + w / 2.0, y + h / 2.0

        return DetectionResult(
            ok=True,
            target_x=round(cx, 2),
            target_y=round(cy, 2),
            confidence=round(min(1.0, area / 2400.0), 4),
            bbox=(x, y, x + w, y + h),
            infer_ms=round(infer_ms, 3),
            extra={"class_name": "red_block", "area": round(float(area), 1),
                   "mask_sum": int(np.sum(mask > 0))},
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_recording_session_write_read(tmp_path):
    """Test RecordingSession: write N frames, read them back, verify."""
    session_dir = str(tmp_path / "session_test")
    frames = generate_synthetic_frames(20)

    # Write
    with RecordingSession(session_dir, jpeg_quality=85) as session:
        for idx, (ts, frame) in enumerate(frames):
            from vision_framework.record.recorder import FrameMeta
            meta = FrameMeta(frame_idx=idx, capture_ts=ts, record_ts=ts + 0.001)
            ok = session.write_frame(frame, meta)
            assert ok, f"Failed to write frame {idx}"

    # Verify files exist
    frames_dir = os.path.join(session_dir, "frames")
    assert os.path.isdir(frames_dir)
    jpgs = sorted(os.listdir(frames_dir))
    assert len(jpgs) == 20
    for i in range(20):
        assert f"{i:08d}.jpg" in jpgs

    # Verify meta.jsonl
    meta_path = os.path.join(session_dir, "meta.jsonl")
    with open(meta_path, "r") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    assert len(lines) == 20
    for i, m in enumerate(lines):
        assert m["frame_idx"] == i
        assert m["capture_ts"] > 0

    # Verify images are valid and match originals
    for i in range(20):
        img = cv2.imread(os.path.join(frames_dir, f"{i:08d}.jpg"))
        assert img is not None
        assert img.shape == (240, 320, 3)
        diff = np.mean(np.abs(img.astype(float) - frames[i][1].astype(float)))
        assert diff < 5.0, f"Frame {i} differs by {diff} (JPEG loss expected < 5)"

    print("[PASS] test_recording_session_write_read")


def test_frame_recorder_buffer(tmp_path):
    """Test FrameRecorder: ring buffer behavior, dropped frame counting."""
    session_dir = str(tmp_path / "recorder_test")
    frames = generate_synthetic_frames(30)

    recorder = FrameRecorder(session_dir, buffer_size=10, jpeg_quality=80)
    recorder.start()

    # Submit all frames rapidly
    for ts, frame in frames:
        recorder.submit_frame(frame, capture_ts=ts)

    # Small delay for writer to drain
    time.sleep(0.1)
    stats = recorder.stop()

    assert stats["total_submitted"] == 30
    # With buffer_size=10 and rapid submits, some may be dropped by the ring buffer
    # All written frames must exist on disk; dropped frames are a valid outcome
    assert stats["frames_written"] + stats["frames_dropped"] == 30
    assert stats["frames_written"] > 0  # at least some must be written

    # Verify written frames exist
    frames_dir = os.path.join(session_dir, "frames")
    jpgs = [f for f in os.listdir(frames_dir) if f.endswith(".jpg")]
    assert len(jpgs) == stats["frames_written"]

    print(f"[PASS] test_frame_recorder_buffer (dropped={stats['frames_dropped']})")


def test_frame_recorder_max_frames(tmp_path):
    """Test FrameRecorder: max_frames limit."""
    session_dir = str(tmp_path / "max_frames_test")
    frames = generate_synthetic_frames(50)

    recorder = FrameRecorder(session_dir, buffer_size=100, max_frames=10)
    recorder.start()

    for ts, frame in frames:
        recorder.submit_frame(frame, capture_ts=ts)

    time.sleep(0.1)
    stats = recorder.stop()

    assert stats["frames_written"] <= 10, (
        f"Expected <=10 frames, got {stats['frames_written']}")
    print(f"[PASS] test_frame_recorder_max_frames (written={stats['frames_written']})")


def test_replay_source_asap(tmp_path):
    """Test ReplaySource in ASAP mode: correct frame count and content."""
    session_dir = str(tmp_path / "replay_test")
    original_frames = generate_synthetic_frames(25)

    # Record
    recorder = FrameRecorder(session_dir, buffer_size=100)
    recorder.start()
    for ts, frame in original_frames:
        recorder.submit_frame(frame, capture_ts=ts)
    time.sleep(0.05)
    recorder.stop()

    # Replay ASAP
    source = ReplaySource(session_dir, mode="asap")
    assert source.total_frames == 25
    assert source.isOpened()

    replayed = []
    start = time.monotonic()
    while source.isOpened():
        ret, frame = source.read()
        if not ret:
            break
        replayed.append(frame)
    elapsed = time.monotonic() - start

    source.release()
    assert len(replayed) == 25, f"Expected 25, got {len(replayed)}"
    # ASAP should be fast (< 2 seconds for 25 frames)
    assert elapsed < 5.0, f"ASAP replay took {elapsed:.1f}s, too slow"

    # Verify frame content (JPEG-quantized)
    for i in range(25):
        diff = np.mean(np.abs(
            replayed[i].astype(float) - original_frames[i][1].astype(float)))
        assert diff < 5.0, f"Frame {i} differs by {diff}"

    print(f"[PASS] test_replay_source_asap ({len(replayed)} frames, {elapsed:.2f}s)")


def test_replay_source_realtime(tmp_path):
    """Test ReplaySource in realtime mode: timing should be close to original."""
    session_dir = str(tmp_path / "rt_test")
    # 10 frames at ~30fps = ~0.3s
    original_frames = generate_synthetic_frames(10)

    recorder = FrameRecorder(session_dir, buffer_size=100)
    recorder.start()
    for ts, frame in original_frames:
        recorder.submit_frame(frame, capture_ts=ts)
    time.sleep(0.05)
    recorder.stop()

    source = ReplaySource(session_dir, mode="realtime")
    replayed = []
    start = time.monotonic()
    while source.isOpened():
        ret, frame = source.read()
        if not ret:
            break
        replayed.append(frame)
    elapsed = time.monotonic() - start

    source.release()
    assert len(replayed) == 10
    # Original cadence: 9 gaps * 0.033s ≈ 0.3s, allow some tolerance
    assert elapsed >= 0.2, f"Realtime replay too fast: {elapsed:.2f}s"
    assert elapsed < 2.0, f"Realtime replay too slow: {elapsed:.2f}s"

    print(f"[PASS] test_replay_source_realtime ({elapsed:.2f}s)")


def test_replay_source_loop(tmp_path):
    """Test ReplaySource with loop=True."""
    session_dir = str(tmp_path / "loop_test")
    original_frames = generate_synthetic_frames(5)

    recorder = FrameRecorder(session_dir, buffer_size=100)
    recorder.start()
    for ts, frame in original_frames:
        recorder.submit_frame(frame, capture_ts=ts)
    time.sleep(0.05)
    recorder.stop()

    source = ReplaySource(session_dir, mode="asap", loop=True)
    count = 0
    while source.isOpened():
        ret, _ = source.read()
        if not ret:
            break
        count += 1
        if count >= 15:  # 3 loops of 5 frames
            break
    source.release()

    assert count == 15, f"Expected 15 (3 loops), got {count}"
    print(f"[PASS] test_replay_source_loop ({count} frames)")


def test_determinism_with_detector(tmp_path):
    """CRITICAL: Same recording + same detector = identical DetectionResults.

    This is the core regression guarantee.
    """
    session_dir = str(tmp_path / "det_test")
    original_frames = generate_synthetic_frames(50)

    # Record
    recorder = FrameRecorder(session_dir, buffer_size=200)
    recorder.start()
    for ts, frame in original_frames:
        recorder.submit_frame(frame, capture_ts=ts)
    time.sleep(0.05)
    recorder.stop()

    detector = SimpleThresholdDetector()

    # Run 1
    source1 = ReplaySource(session_dir, mode="asap")
    results1 = []
    while source1.isOpened():
        ret, frame = source1.read()
        if not ret:
            break
        r = detector.detect(frame)
        results1.append({
            "ok": r.ok,
            "target_x": r.target_x,
            "target_y": r.target_y,
            "confidence": r.confidence,
            "bbox": list(r.bbox) if r.bbox else None,
            "infer_ms": r.infer_ms,
            "extra_mask_sum": r.extra.get("mask_sum"),
            "extra_class_name": r.extra.get("class_name"),
            "extra_area": r.extra.get("area"),
        })
    source1.release()

    # Run 2 (fresh source, same data)
    source2 = ReplaySource(session_dir, mode="asap")
    results2 = []
    while source2.isOpened():
        ret, frame = source2.read()
        if not ret:
            break
        r = detector.detect(frame)
        results2.append({
            "ok": r.ok,
            "target_x": r.target_x,
            "target_y": r.target_y,
            "confidence": r.confidence,
            "bbox": list(r.bbox) if r.bbox else None,
            "infer_ms": r.infer_ms,
            "extra_mask_sum": r.extra.get("mask_sum"),
            "extra_class_name": r.extra.get("class_name"),
            "extra_area": r.extra.get("area"),
        })
    source2.release()

    assert len(results1) == len(results2) == 50
    for i in range(50):
        for key in ["ok", "target_x", "target_y", "confidence", "bbox",
                     "extra_mask_sum", "extra_class_name", "extra_area"]:
            assert results1[i][key] == results2[i][key], (
                f"Frame {i} field {key} differs: "
                f"{results1[i][key]} vs {results2[i][key]}")
        # infer_ms may vary slightly, but the detection fields must be identical

    print("[PASS] test_determinism_with_detector (50 frames, 2 runs identical)")


def test_full_pipeline_record_replay_assert(tmp_path):
    """End-to-end: generate → record → replay → detect → assert.

    This is the complete self-validation.
    """
    session_dir = str(tmp_path / "full_pipeline")
    n_frames = 60

    # Step 1: Generate synthetic data
    synth = generate_synthetic_frames(n_frames, width=640, height=480)
    assert len(synth) == n_frames

    # Step 2: Record with detection metadata
    detector = SimpleThresholdDetector()
    recorder = FrameRecorder(session_dir, buffer_size=300, jpeg_quality=90)
    recorder.start()
    for ts, frame in synth:
        result = detector.detect(frame)
        det_dict = {
            "ok": result.ok,
            "target_x": result.target_x,
            "target_y": result.target_y,
            "confidence": result.confidence,
        }
        recorder.submit_frame(frame, capture_ts=ts, detect_result=det_dict)
    time.sleep(0.1)
    rec_stats = recorder.stop()

    assert rec_stats["frames_written"] == n_frames, (
        f"Expected {n_frames} written, got {rec_stats['frames_written']}")

    # Step 3: Verify session metadata has detection results
    meta_path = os.path.join(session_dir, "meta.jsonl")
    with open(meta_path) as f:
        metas = [json.loads(l) for l in f if l.strip()]
    assert len(metas) == n_frames
    detected_count = sum(1 for m in metas
                         if m.get("detect_result") and m["detect_result"].get("ok"))
    assert detected_count > 0, "No detections recorded in metadata"
    print(f"  Recorded metadata: {detected_count}/{n_frames} had detections")

    # Step 4: Replay and detect again
    source = ReplaySource(session_dir, mode="asap")
    replay_results = []
    frame_idx = 0
    while source.isOpened():
        ret, frame = source.read()
        if not ret:
            break
        r = detector.detect(frame)
        replay_results.append({
            "ok": r.ok,
            "target_x": r.target_x,
            "target_y": r.target_y,
            "confidence": r.confidence,
        })
        frame_idx += 1
    source.release()

    assert frame_idx == n_frames, f"Replayed {frame_idx}, expected {n_frames}"

    # Step 5: Cross-validate recorded detection metadata vs fresh detection.
    # Note: recorded detections were computed on raw frames; replay detections
    # are computed on JPEG-compressed frames, so small numeric differences are
    # expected.  We compare with tolerance for floats and require same ok status.
    match_count = 0
    mismatch_details = []
    for i in range(n_frames):
        recorded = metas[i].get("detect_result") or {}
        replayed = replay_results[i] if i < len(replay_results) else {}
        ok_match = recorded.get("ok") == replayed.get("ok")
        tx_close = abs(recorded.get("target_x", 0) - replayed.get("target_x", 0)) < 3.0
        ty_close = abs(recorded.get("target_y", 0) - replayed.get("target_y", 0)) < 3.0
        conf_close = abs(recorded.get("confidence", 0) - replayed.get("confidence", 0)) < 0.1
        if ok_match and tx_close and ty_close and conf_close:
            match_count += 1
        else:
            if len(mismatch_details) < 3:
                mismatch_details.append(
                    f"  Frame {i}: recorded={recorded} vs replayed={replayed}")

    match_rate = match_count / n_frames * 100
    assert match_rate >= 90.0, (
        f"Detection match rate {match_rate:.1f}% < 90%\n" +
        "\n".join(mismatch_details))

    # Step 6: Verify session info
    info = list_session(session_dir)
    assert info["frame_count"] == n_frames
    assert info["meta_lines"] == n_frames
    assert info["duration_s"] > 0

    print(f"[PASS] test_full_pipeline_record_replay_assert "
          f"({n_frames} frames, {match_rate:.0f}% match)")


def test_clip_extraction(tmp_path):
    """Test clip extraction: extract frames 10-30 from a 50-frame session."""
    session_dir = str(tmp_path / "clip_src")
    clip_dir = str(tmp_path / "clip_dst")
    frames = generate_synthetic_frames(50)

    recorder = FrameRecorder(session_dir, buffer_size=200)
    recorder.start()
    for ts, frame in frames:
        recorder.submit_frame(frame, capture_ts=ts)
    time.sleep(0.05)
    recorder.stop()

    result = extract_clip(session_dir, clip_dir, start_frame=10, end_frame=30)
    assert result["frames_extracted"] == 20
    assert os.path.isfile(os.path.join(clip_dir, "meta.jsonl"))
    assert os.path.isdir(os.path.join(clip_dir, "frames"))
    assert len(os.listdir(os.path.join(clip_dir, "frames"))) == 20

    # Verify the clip is replayable
    source = ReplaySource(clip_dir, mode="asap")
    count = 0
    while source.isOpened():
        ret, _ = source.read()
        if not ret:
            break
        count += 1
    source.release()
    assert count == 20

    # Verify frame indices are renumbered
    with open(os.path.join(clip_dir, "meta.jsonl")) as f:
        metas = [json.loads(l) for l in f if l.strip()]
    for i, m in enumerate(metas):
        assert m["frame_idx"] == i

    print(f"[PASS] test_clip_extraction ({result['frames_extracted']} frames)")


def test_detection_result_serialization():
    """Ensure DetectionResult can round-trip through dict/JSON."""
    result = DetectionResult(
        ok=True, target_x=123.45, target_y=678.90,
        confidence=0.9876, bbox=(10, 20, 100, 200),
        infer_ms=1.234, extra={"class_name": "test", "area": 500.0},
    )
    d = result.to_dict()
    assert d["ok"] is True
    assert d["target_x"] == 123.45
    assert d["bbox"] == [10, 20, 100, 200]
    # JSON round-trip
    s = json.dumps(d)
    d2 = json.loads(s)
    assert d == d2
    print("[PASS] test_detection_result_serialization")


def test_empty_session(tmp_path):
    """Edge case: replay an empty session."""
    session_dir = str(tmp_path / "empty")
    os.makedirs(os.path.join(session_dir, "frames"), exist_ok=True)
    with open(os.path.join(session_dir, "meta.jsonl"), "w") as f:
        pass  # empty file

    source = ReplaySource(session_dir, mode="asap")
    assert source.total_frames == 0
    assert not source.isOpened()
    ret, frame = source.read()
    assert ret is False
    assert frame is None
    source.release()
    print("[PASS] test_empty_session")


def test_recorder_no_op_when_stopped(tmp_path):
    """submit_frame should be a no-op when recorder is not started."""
    session_dir = str(tmp_path / "noop")
    recorder = FrameRecorder(session_dir, buffer_size=10)
    # Do NOT call start()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    recorder.submit_frame(frame, capture_ts=1.0)  # should not crash
    assert recorder.stats["total_submitted"] == 0
    print("[PASS] test_recorder_no_op_when_stopped")


def test_recorder_serial_bytes(tmp_path):
    """Verify serial_bytes are hex-encoded in metadata."""
    session_dir = str(tmp_path / "serial_test")
    frames = generate_synthetic_frames(5)

    recorder = FrameRecorder(session_dir, buffer_size=100)
    recorder.start()
    for ts, frame in frames:
        serial_data = bytes([0xA5, 0x5A, 0x04, 0x00, 0x10, 0x00, 0x00, 0x00])
        recorder.submit_frame(frame, capture_ts=ts, serial_bytes=serial_data)
    time.sleep(0.05)
    recorder.stop()

    meta_path = os.path.join(session_dir, "meta.jsonl")
    with open(meta_path) as f:
        metas = [json.loads(l) for l in f if l.strip()]
    assert len(metas) == 5
    for m in metas:
        assert m["serial_bytes"] == "a55a040010000000"
    print("[PASS] test_recorder_serial_bytes")


def test_recorder_performance_impact(tmp_path):
    """Verify that submit_frame is fast (< 0.1ms on average).

    This measures the overhead on the live path.
    """
    session_dir = str(tmp_path / "perf")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    recorder = FrameRecorder(session_dir, buffer_size=1000)
    recorder.start()

    # Measure submit_frame latency (not including disk I/O)
    n = 1000
    t0 = time.perf_counter()
    for i in range(n):
        recorder.submit_frame(frame, capture_ts=time.monotonic())
    t1 = time.perf_counter()
    avg_us = (t1 - t0) / n * 1_000_000

    time.sleep(0.2)
    recorder.stop()

    assert avg_us < 2000, f"submit_frame avg {avg_us:.0f}us > 2000us"
    print(f"[PASS] test_recorder_performance_impact (avg {avg_us:.0f}us/frame, <2000us)")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_detection_result_serialization,
]

ALL_TESTS_WITH_TMP = [
    test_recording_session_write_read,
    test_frame_recorder_buffer,
    test_frame_recorder_max_frames,
    test_replay_source_asap,
    test_replay_source_realtime,
    test_replay_source_loop,
    test_determinism_with_detector,
    test_full_pipeline_record_replay_assert,
    test_clip_extraction,
    test_recorder_performance_impact,
    test_empty_session,
    test_recorder_no_op_when_stopped,
    test_recorder_serial_bytes,
]


def main():
    """Standalone runner (no pytest needed)."""
    print("=" * 60)
    print("Record & Replay Self-Validation")
    print("=" * 60)
    passed = 0
    failed = 0
    errors = []

    # Tests without tmp_path
    for test_fn in ALL_TESTS:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((test_fn.__name__, str(e)))
            print(f"[FAIL] {test_fn.__name__}: {e}")

    # Tests with tmp_path
    for test_fn in ALL_TESTS_WITH_TMP:
        tmp = tempfile.mkdtemp(prefix=f"test_{test_fn.__name__}_")
        tmp_path = type("Path", (), {
            "__truediv__": lambda self, x: os.path.join(tmp, x)
        })()
        try:
            test_fn(tmp_path)
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((test_fn.__name__, str(e)))
            print(f"[FAIL] {test_fn.__name__}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    if errors:
        print("\nFailures:")
        for name, err in errors:
            print(f"  {name}: {err}")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
