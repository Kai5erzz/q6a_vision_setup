# CAN Bus Testing Guide for Q6A Vision Gimbal

## Prerequisites

- CAN device configured (run `./scripts/ccan_setup.sh can0 1000000`)
- `can-utils` installed (`sudo apt install can-utils`)
- External CAN transceiver connected to Q6A GPIO CAN_TX / CAN_RX pins

## Basic Tests

### 1. Listen for CAN frames

```bash
candump can0
```

Press `Ctrl+C` to stop. If the bus is idle, you'll see nothing — that's normal.

### 2. Send a test CAN frame

```bash
cansend can0 123#1122334455667788
```

This sends a frame with:
- CAN ID: 0x123
- Data: 0x11 0x22 0x33 0x44 0x55 0x66 0x77 0x88

### 3. Loopback test (no external device needed)

```bash
# Set loopback mode
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback on
sudo ip link set can0 up

# In terminal 1: listen
candump can0 &

# In terminal 2: send
cansend can0 123#AABBCCDD

# You should see the frame echoed back
```

### 4. Continuous send for stress testing

```bash
# Send 1000 frames at 10ms interval
cansend -g 10 -c 1000 can0 123#1122334455667788
```

### 5. Monitor CAN bus statistics

```bash
ip -details -statistics link show can0
```

Look for:
- `state ERROR-ACTIVE` (good) vs `state ERROR-WARNING` or `BUS-OFF` (bad)
- TX/RX counters
- Error counters (should be 0 on a healthy bus)

## Gimbal Protocol Example

For the 4310 yaw + 2804 pitch gimbal, a simple protocol could be:

| CAN ID | Direction | Payload | Description |
|--------|-----------|---------|-------------|
| 0x100  | Q6A → STM32 | `err_x(2B) err_y(2B) conf(1B)` | Vision target error |
| 0x200  | STM32 → Q6A | `yaw_angle(4B) pitch_angle(4B)` | Current gimbal angles |
| 0x300  | Q6A → STM32 | `mode(1B)` | Control mode switch |

### Example: send vision target to STM32

```bash
# err_x=100, err_y=-50, conf=200 (scaled)
cansend can0 100#0064FFCEC8
```

## Troubleshooting

| Symptom | Likely Cause |
|---------|-------------|
| `cansend` hangs | No CAN transceiver, or bus-off |
| `candump` shows nothing | Wrong bitrate, no other device on bus |
| High error counters | Wiring issue, missing termination resistor (120Ω) |
| `Network is down` | Interface not up, run `can_setup.sh` first |
| `Cannot find device "can0"` | Device tree overlay not loaded, or CAN pins not muxed |
