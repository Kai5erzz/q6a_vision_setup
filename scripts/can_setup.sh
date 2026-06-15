#!/bin/bash
# CAN Bus Setup Script for Q6A Vision Gimbal
# Usage: ./can_setup.sh [device] [bitrate]
# Example: ./can_setup.sh can0 1000000

CAN_DEV="${1:-can0}"
BITRATE="${2:-1000000}"

echo "=== CAN Setup ==="
echo "Device:  $CAN_DEV"
echo "Bitrate: $BITRATE bps"
echo ""

# Check if CAN device exists
if ! ip link show "$CAN_DEV" &>/dev/null; then
    echo "[ERROR] CAN device '$CAN_DEV' not found!"
    echo ""
    echo "Troubleshooting for Radxa Dragon Q6A:"
    echo "  1. Check if CAN pins are configured in device tree overlay"
    echo "  2. Verify external CAN transceiver is connected (e.g. TJA1050, SN65HVD230)"
    echo "  3. Check kernel driver: lsmod | grep can"
    echo "  4. Check dmesg for CAN-related errors: dmesg | grep -i can"
    echo "  5. Verify CAN_TX and CAN_RX pins on Q6A GPIO header"
    echo ""
    echo "Available network interfaces:"
    ip link show
    exit 1
fi

echo "[INFO] Bringing down $CAN_DEV..."
sudo ip link set "$CAN_DEV" down 2>&1
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to bring down $CAN_DEV"
    exit 1
fi

echo "[INFO] Setting bitrate to $BITRATE bps..."
sudo ip link set "$CAN_DEV" type can bitrate "$BITRATE" 2>&1
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to set bitrate. Check if CAN controller supports $BITRATE bps."
    exit 1
fi

echo "[INFO] Bringing up $CAN_DEV..."
sudo ip link set "$CAN_DEV" up 2>&1
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to bring up $CAN_DEV"
    exit 1
fi

echo ""
echo "=== CAN interface details ==="
ip -details link show "$CAN_DEV"

echo ""
echo "[DONE] $CAN_DEV is up at $BITRATE bps."
echo ""
echo "Test with:"
echo "  candump $CAN_DEV          # listen for messages"
echo "  cansend $CAN_DEV 123#1122334455667788  # send a test frame"
