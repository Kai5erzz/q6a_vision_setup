#!/usr/bin/env python3
"""
Camera profile loader for Q6A Vision Setup.

Loads camera_profiles.yaml and applies environment variable overrides.

Usage:
    python3 camera_profiles.py yolo_clear
    python3 camera_profiles.py e2025_fast
    python3 camera_profiles.py --list
"""

import os
import sys

import yaml

_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "camera_profiles.yaml"
)

# Environment variable names that override profile fields
_ENV_OVERRIDES = {
    "Q6A_CAMERA_DEVICE": "device",
    "Q6A_CAMERA_WIDTH": "width",
    "Q6A_CAMERA_HEIGHT": "height",
    "Q6A_CAMERA_FOURCC": "fourcc",
    "Q6A_CAMERA_FPS": "requested_fps",
}

# Fields that should be cast to int
_INT_FIELDS = {"width", "height", "requested_fps", "expected_fps",
               "preview_width", "preview_height", "preview_fps", "jpeg_quality"}


def load_profiles(config_path=None):
    """Load all profiles from YAML config.

    Returns:
        dict: {profile_name: {field: value, ...}, ...}
    """
    path = config_path or _CONFIG_PATH
    if not os.path.isfile(path):
        print(f"[ERROR] Camera profiles config not found: {path}")
        print("[INFO]  Create it with the camera_profiles.yaml template.")
        sys.exit(1)

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if not data or "profiles" not in data:
        print(f"[ERROR] No 'profiles' key in {path}")
        sys.exit(1)

    return data["profiles"]


def get_profile(name, config_path=None):
    """Get a single profile by name, with env var overrides applied.

    Args:
        name: Profile name (e.g. 'yolo_clear', 'e2025_fast')
        config_path: Optional path to YAML config

    Returns:
        dict with all profile fields, env overrides applied
    """
    profiles = load_profiles(config_path)
    if name not in profiles:
        available = ", ".join(profiles.keys())
        print(f"[ERROR] Profile '{name}' not found. Available: {available}")
        sys.exit(1)

    profile = dict(profiles[name])
    profile["_name"] = name

    # Apply environment variable overrides
    for env_var, field in _ENV_OVERRIDES.items():
        val = os.environ.get(env_var)
        if val is not None:
            if field in _INT_FIELDS:
                try:
                    val = int(val)
                except ValueError:
                    print(f"[WARNING] Cannot convert {env_var}={val!r} to int, ignoring")
                    continue
            profile[field] = val
            print(f"[PROFILE] Override: {field} = {val} (from {env_var})")

    return profile


def print_profile(profile):
    """Pretty-print a profile."""
    name = profile.get("_name", "unknown")
    print(f"[PROFILE] {name}")
    print(f"  description:   {profile.get('description', '')}")
    print(f"  use_case:      {profile.get('use_case', '')}")
    print(f"  device:        {profile.get('device', '')}")
    print(f"  capture:       {profile.get('width')}x{profile.get('height')} "
          f"{profile.get('fourcc')} {profile.get('requested_fps')}fps "
          f"(expected ~{profile.get('expected_fps')}fps)")
    print(f"  preview:       {profile.get('preview_width')}x{profile.get('preview_height')} "
          f"@{profile.get('preview_fps')}fps jpeg_q={profile.get('jpeg_quality')}")


def get_profile_as_args(profile):
    """Convert profile dict to argparse-style namespace for compatibility.

    Returns an object with attributes matching argparse output.
    """
    class ProfileArgs:
        pass

    args = ProfileArgs()
    args.device = profile.get("device", "/dev/video2")
    args.width = profile.get("width", 1280)
    args.height = profile.get("height", 720)
    args.fourcc = profile.get("fourcc", "MJPG")
    args.fps = profile.get("requested_fps", 30)
    args.preview_width = profile.get("preview_width", 640)
    args.preview_height = profile.get("preview_height", 360)
    args.preview_fps = profile.get("preview_fps", 15)
    args.jpeg_quality = profile.get("jpeg_quality", 65)
    args.profile_name = profile.get("_name", "")
    args.profile_use_case = profile.get("use_case", "")
    args.profile_expected_fps = profile.get("expected_fps", 0)
    return args


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 camera_profiles.py <profile_name>")
        print("       python3 camera_profiles.py --list")
        print()
        print("Available profiles:")
        profiles = load_profiles()
        for name, p in profiles.items():
            print(f"  {name:20s} -- {p.get('description', '')}")
        return

    if sys.argv[1] == "--list":
        profiles = load_profiles()
        for name, p in profiles.items():
            print(f"  {name}:")
            print(f"    {p.get('description', '')}")
            print(f"    {p.get('width')}x{p.get('height')} {p.get('fourcc')} "
                  f"{p.get('requested_fps')}fps -> ~{p.get('expected_fps')}fps")
        return

    name = sys.argv[1]
    profile = get_profile(name)
    print_profile(profile)


if __name__ == "__main__":
    main()
