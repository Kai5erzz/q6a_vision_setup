# comm — 通用上下位机串口通信库

## 概述

通用二进制串口通信协议，用于 Q6A / Jetson 与 STM32 下位机通信。

- 纯 Python 实现，无 ROS / Docker 依赖
- 仅依赖 pyserial
- 支持 Linux / Jetson / Q6A
- 协议设计便于 STM32 C 端实现

## 帧格式

```
字节偏移  长度    字段       说明
0         1      SOF1       固定 0xAA
1         1      SOF2       固定 0x55
2         1      VERSION    当前 0x01
3         1      MSG_ID     消息类型
4         2      SEQ        uint16 LE，自增序号
6         1      FLAGS      标志位（当前 0）
7         2      LEN        uint16 LE，payload 长度
9         N      PAYLOAD    0..512 bytes
9+N       2      CRC16      uint16 LE，CRC-16/CCITT-FALSE
```

总帧长 = 11 + N（N 为 payload 长度）

## CRC-16/CCITT-FALSE

```
算法参数：
  多项式 poly   = 0x1021
  初始值 init   = 0xFFFF
  异或值 xorout = 0x0000
  输入反转      = False
  输出反转      = False

计算范围：从 VERSION 到 PAYLOAD 末尾（不含 SOF 和 CRC 本身）

测试向量：
  输入 b"123456789" → 输出 0x29B1
```

## 消息类型

| ID    | 名称              | Payload 说明 |
|-------|-------------------|-------------|
| 0x01  | HEARTBEAT         | uptime_ms(u32) + status(u8) |
| 0x02  | PING              | timestamp_ms(u32) |
| 0x03  | PONG              | timestamp_ms(u32) |
| 0x10  | VISION_TARGET     | 见下表 |
| 0x11  | VISION_TARGET_EXT | 见下表 |
| 0x20  | GIMBAL_CMD        | 预留 |
| 0x21  | GIMBAL_STATUS     | 预留 |
| 0x30  | PARAM_SET         | 预留 |
| 0x31  | PARAM_ACK         | 预留 |
| 0x40  | DEBUG_TEXT        | UTF-8 文本 |
| 0x41  | DEBUG_FLOATS      | timestamp_ms(u32) + count(u8) + float32[count] |

## VISION_TARGET 格式 (22 bytes)

```
偏移  长度  类型     字段
0     1     uint8    status (0=LOST, 1=OK, 2=NO_TARGET, 3=NO_LASER)
1     1     uint8    target_id
2     4     float32  cx
6     4     float32  cy
10    4     float32  err_x
14    4     float32  err_y
18    4     float32  confidence
```

## VISION_TARGET_EXT 格式 (48 bytes)

```
偏移  长度  类型     字段
0     1     uint8    status
1     1     uint8    target_id
2     2     int16    class_id
4     4     float32  cx
8     4     float32  cy
12    4     float32  err_x
16    4     float32  err_y
20    4     float32  yaw_error_deg
24    4     float32  pitch_error_deg
28    4     float32  confidence
32    4     float32  bbox_x1
36    4     float32  bbox_y1
40    4     float32  bbox_x2
44    4     float32  bbox_y2
```

## 快速开始

```python
from comm.serial_link import SerialLink

# 发送端
with SerialLink("/dev/ttyUSB0", 115200) as link:
    link.send_vision_target(1, 0, 320.0, 240.0, 10.0, -5.0, 0.95)

# 接收端
with SerialLink("/dev/ttyS6", 115200) as link:
    while True:
        for pkt in link.read_packets():
            print(f"msg_id=0x{pkt.msg_id:02X} seq={pkt.seq}")
```

## 扫描串口

```bash
python3 ~/q6a_vision_setup/scripts/list_serial_ports.py
```

## 发送测试

```bash
python3 ~/q6a_vision_setup/tools/send_comm_demo.py \
    --port /dev/ttyUSB0 --baud 115200 --mode vision_sine --rate 20
```

## 接收测试

```bash
python3 ~/q6a_vision_setup/tools/recv_comm_demo.py \
    --port /dev/ttyS6 --baud 115200 --hex --csv
```

## 单元测试

```bash
python3 -m pytest ~/q6a_vision_setup/tests/test_comm_protocol.py -v
```

## STM32 C 端移植注意事项

1. **字节序**：所有多字节数值统一 little-endian
2. **CRC16**：使用 CRC-16/CCITT-FALSE（poly=0x1021, init=0xFFFF）
3. **状态机**：用状态机逐字节查找帧头 0xAA 0x55
4. **半包/粘包**：维护接收缓冲区，累积到完整帧再解析
5. **超时**：帧头后超过一定时间（如 100ms）未收完整帧则丢弃
6. **最大 payload**：建议 256 bytes，解析器支持配置
7. **序列号**：用于检测丢帧，0~65535 循环

## 常见串口设备名

| 设备名 | 说明 |
|--------|------|
| /dev/ttyUSB0 | USB 转串口（CH340/CP2102/FTDI） |
| /dev/ttyACM0 | USB CDC ACM（Arduino 等） |
| /dev/ttyS* | 板载 UART（Q6A UART6 = /dev/ttyS6） |
| /dev/ttyTHS* | Jetson UART |
| /dev/ttyHS* | 高速 UART |
