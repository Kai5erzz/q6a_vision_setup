#!/usr/bin/env bash
set -euo pipefail

for dev in /dev/video*; do
  [ -e "$dev" ] || continue
  name_file="/sys/class/video4linux/$(basename "$dev")/name"
  name=""
  [ -f "$name_file" ] && name="$(cat "$name_file")"
  echo "$dev $name"
  v4l2-ctl -d "$dev" --list-formats-ext 2>/dev/null | sed 's/^/  /' || true
done
