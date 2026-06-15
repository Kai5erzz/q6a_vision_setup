#!/bin/bash
# List all available cameras and their formats on Q6A

echo "=== /dev/video* devices ==="
ls -la /dev/video* 2>&1

echo ""
echo "=== v4l2-ctl --list-devices ==="
v4l2-ctl --list-devices 2>&1

echo ""
echo "=== v4l2-ctl formats for /dev/video2 (1080P USB Camera) ==="
v4l2-ctl --list-formats-ext -d /dev/video2 2>&1

echo ""
echo "=== Video device names ==="
for i in 0 1 2 3; do
    name=$(cat /sys/class/video4linux/video$i/name 2>/dev/null)
    echo "  /dev/video$i: $name"
done

echo ""
echo "=== Camera listing complete ==="
