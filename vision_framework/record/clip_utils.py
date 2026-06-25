"""Clip extraction utilities for trimming recorded sessions."""

import json
import os
import shutil

import cv2


def extract_clip(session_dir: str, output_dir: str,
                 start_frame: int = 0, end_frame: int = -1) -> dict:
    """Extract a sub-clip from a recorded session.

    Args:
        session_dir: source session directory.
        output_dir: destination directory (created if needed).
        start_frame: first frame index to include (0-based).
        end_frame: last frame index (exclusive, -1 = all remaining).

    Returns:
        dict with stats: frames extracted, output path, etc.
    """
    meta_path = os.path.join(session_dir, "meta.jsonl")
    frames_dir = os.path.join(session_dir, "frames")

    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"meta.jsonl not found: {meta_path}")

    # Load all metadata
    metas = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                metas.append(json.loads(line))

    total = len(metas)
    if end_frame < 0:
        end_frame = total
    start_frame = max(0, min(start_frame, total))
    end_frame = max(start_frame, min(end_frame, total))

    os.makedirs(output_dir, exist_ok=True)
    out_frames = os.path.join(output_dir, "frames")
    os.makedirs(out_frames, exist_ok=True)
    out_meta_path = os.path.join(output_dir, "meta.jsonl")

    extracted = 0
    with open(out_meta_path, "w", encoding="utf-8") as mf:
        for new_idx, old_idx in enumerate(range(start_frame, end_frame)):
            src_img = os.path.join(frames_dir, f"{old_idx:08d}.jpg")
            dst_img = os.path.join(out_frames, f"{new_idx:08d}.jpg")
            if not os.path.isfile(src_img):
                continue
            shutil.copy2(src_img, dst_img)
            meta = metas[old_idx]
            meta["frame_idx"] = new_idx
            mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
            extracted += 1

    return {
        "source": session_dir,
        "output": output_dir,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "frames_extracted": extracted,
    }


def list_session(session_dir: str) -> dict:
    """Return basic info about a recorded session."""
    meta_path = os.path.join(session_dir, "meta.jsonl")
    frames_dir = os.path.join(session_dir, "frames")

    frame_count = 0
    if os.path.isdir(frames_dir):
        frame_count = len([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])

    meta_lines = 0
    first_ts = 0.0
    last_ts = 0.0
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    m = json.loads(line)
                    if meta_lines == 0:
                        first_ts = m.get("capture_ts", 0.0)
                    last_ts = m.get("capture_ts", 0.0)
                    meta_lines += 1

    duration = last_ts - first_ts if first_ts > 0 and last_ts > first_ts else 0.0
    return {
        "session_dir": session_dir,
        "frame_count": frame_count,
        "meta_lines": meta_lines,
        "duration_s": round(duration, 2),
    }
