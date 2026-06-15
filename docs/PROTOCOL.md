# Q6A ↔ STM32 通用二进制串口通信协议 v1.0

## 1. 物理层

| 参数 | 值 |
|------|-----|
| 接口 | UART / 蓝牙串口 |
| 波特率 | 115200 |
| 数据位 | 8 |
| 停止位 | 1 |
| 校验 | None |
| 流控 | None |
| 字节序 | Little-Endian |

## 2. 帧格式

```
偏移  长度  字段         说明
0     1     SOF1         帧头 0xAA
1     1     SOF2         帧头 0x55
2     1     VERSION      协议版本 0x01
3     1     MSG_ID       消息类型
4     2     SEQ          序号 uint16 LE (0~65535 循环)
6     1     FLAGS        标志位 (当前 0x00)
7     2     PAYLOAD_LEN  载荷长度 uint16 LE
9     N     PAYLOAD      载荷数据
9+N   2     CRC16        校验 uint16 LE
```

帧总长 = 9 + N + 2 = 11 + N 字节

## 3. CRC-16 校验

```
算法:       CRC-16/CCITT-FALSE
多项式:     0x1021
初始值:     0xFFFF
异或输出:   0x0000
输入反转:   False
输出反转:   False

计算范围:   VERSION ~ PAYLOAD 末尾 (偏移 2 ~ 6+N)
            不包含 SOF1/SOF2，不包含 CRC 本身

测试向量:   crc16_ccitt_false(b"123456789") == 0x29B1
```

## 4. 消息类型

| MSG_ID | 名称 | 方向 | 载荷长度 | 帧长 | 说明 |
|--------|------|------|----------|------|------|
| 0x01 | HEARTBEAT | 双向 | 5 | 16 | 心跳 |
| 0x02 | PING | →下 | 4 | 15 | 测试请求 |
| 0x03 | PONG | ←下 | 4 | 15 | 测试应答 |
| **0x10** | **VISION_TARGET** | **→下** | **22** | **33** | **视觉目标 (主用)** |
| 0x11 | VISION_TARGET_EXT | →下 | 48 | 59 | 扩展视觉目标 |
| 0x40 | DEBUG_TEXT | 双向 | N | 11+N | 调试文本 |
| 0x41 | DEBUG_FLOATS | 双向 | 5+N*4 | 16+N*4 | 调试浮点数 |

## 5. VISION_TARGET (0x10) — 高速视觉目标包

**发送频率: 200 Hz (默认)**
**帧长: 33 字节 (9 头 + 22 载荷 + 2 CRC)**
**单帧传输: ~2.9ms @ 115200bps**

```
偏移  长度  类型      字段           说明
0     1     uint8     status         0=LOST, 1=OK
1     1     uint8     target_id      目标 ID (通常 0)
2     4     float32   cx             目标中心 X (像素)
6     4     float32   cy             目标中心 Y (像素)
10    4     float32   err_x          cx - 图像宽度/2
14    4     float32   err_y          cy - 图像高度/2
18    4     float32   confidence     置信度 0.0~1.0
```

载荷: 22 字节
整帧: 9 + 22 + 2 = 33 字节

### 状态码

| 值 | 名称 | 说明 |
|----|------|------|
| 0 | LOST | 无目标 |
| 1 | OK | 目标有效 |

### 无目标时

```
status = 0
cx = 0.0
cy = 0.0
err_x = 0.0
err_y = 0.0
confidence = 0.0
```

### 有目标时

```
status = 1
cx = 目标中心 X (像素坐标)
cy = 目标中心 Y (像素坐标)
err_x = cx - 320  (640x480 图像, 中心=320)
err_y = cy - 240  (640x480 图像, 中心=240)
confidence = 0.0 ~ 1.0
```

## 6. 帧示例 (hex)

### VISION_TARGET: 目标在 (320, 240), err=(0,0), conf=1.0, status=OK

```
AA 55          ← SOF
01             ← VERSION
10             ← MSG_ID = VISION_TARGET
01 00          ← SEQ = 1
00             ← FLAGS = 0
16 00          ← PAYLOAD_LEN = 22 (uint16 LE)
01             ← status = 1 (OK)
00             ← target_id = 0
00 00 A0 43    ← cx = 320.0
00 00 70 43    ← cy = 240.0
00 00 00 00    ← err_x = 0.0
00 00 00 00    ← err_y = 0.0
00 00 80 3F    ← confidence = 1.0
XX XX          ← CRC16 (计算得出)
```

实际 hex: `aa55 01 10 0100 00 1600 01 00 0000a043 00007043 00000000 00000000 0000803f 519a`
```
aa 55          SOF
01             VERSION
10             MSG_ID
01 00          SEQ=1
00             FLAGS
16 00          LEN=22
01             status=OK
00             target_id=0
0000a043       cx=320.0
00007043       cy=240.0
00000000       err_x=0.0
00000000       err_y=0.0
0000803f       confidence=1.0
51 9a          CRC16
```

## 7. 带宽计算

| 发送率 | 帧长 | 数据率 | 115200bps 占用 |
|--------|------|--------|---------------|
| 100 Hz | 33 B | 3.3 KB/s | 29% |
| 200 Hz | 33 B | 6.6 KB/s | 57% |
| 300 Hz | 33 B | 9.9 KB/s | 86% |

**默认: 200 Hz (57% 总线占用, 余量充足)**

## 8. 时序

```
Q6A (发送端)                        STM32 (接收端)
    |                                    |
    |-- VISION_TARGET (33B, 200Hz) ----->|
    |   每 5ms 发一帧                    |  解析 + 校验 CRC
    |                                    |  更新目标状态
    |                                    |  驱动云台 PID
    |                                    |
    |-- HEARTBEAT (14B, 1Hz) ----------->|  心跳检测
    |                                    |
```

## 9. STM32 接收状态机

```
┌──────────┐
│  IDLE    │ ← 等待 0xAA
└────┬─────┘
     │ 收到 0xAA
     ▼
┌──────────┐
│  SOF2    │ ← 等待 0x55
└────┬─────┘
     │ 收到 0x55
     ▼
┌──────────┐
│  HEADER  │ ← 读取 7 字节 (ver, msg_id, seq, flags, payload_len)
└────┬─────┘
     │
     ▼
┌──────────┐
│ PAYLOAD  │ ← 读取 payload_len 字节
└────┬─────┘
     │
     ▼
┌──────────┐
│   CRC    │ ← 读取 2 字节 CRC, 校验
└────┬─────┘
     │ CRC 正确 → 输出一帧
     │ CRC 错误 → 丢弃, 回 IDLE
     ▼
   回到 IDLE
```

## 10. Python 发送端代码

```python
from comm.protocol import encode_packet
from comm.messages import MSG_VISION_TARGET, pack_vision_target, VISION_OK

payload = pack_vision_target(
    status=VISION_OK,
    target_id=0,
    cx=320.0, cy=240.0,
    err_x=0.0, err_y=0.0,
    confidence=1.0,
)
frame = encode_packet(MSG_VISION_TARGET, seq=1, payload=payload)
serial.write(frame)  # 33 bytes
```

## 11. Python 接收端代码

```python
from comm.protocol import StreamParser
from comm.messages import unpack_vision_target, MSG_VISION_TARGET

parser = StreamParser()
while True:
    data = serial.read(serial.in_waiting or 1)
    for pkt in parser.feed(data):
        if pkt.msg_id == MSG_VISION_TARGET:
            t = unpack_vision_target(pkt.payload)
            print(f"cx={t['cx']:.1f} err=({t['err_x']:.1f},{t['err_y']:.1f})")
```

## 12. 运行命令

```bash
# Q6A 发送端 (200Hz, 640x480@400fps)
python3 scripts/yellow_tracker_serial_hs.py \
    --port /dev/ttyHS1 --baud 115200 --send-rate 200

# 接收端
python3 scripts/track_packet_receiver.py \
    --port /dev/ttyHS1 --baud 115200

# 或通用接收
python3 tools/recv_comm_demo.py \
    --port /dev/ttyHS1 --baud 115200 --hex --csv
```
