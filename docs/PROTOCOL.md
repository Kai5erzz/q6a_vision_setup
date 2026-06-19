# 通用二进制串口协议

## 1. 设计目标

本协议为电赛/机器人视觉系统提供**通用的二进制帧壳**，用于上位机（Q6A/Jetson/x86）和下位机（STM32/ESP32 等）之间的串口通信。

**核心原则：本协议只规定"外层帧壳"，不规定"内容语义"。**

- 帧壳负责：帧头识别、长度解析、CRC 校验、帧尾确认、半包/粘包/噪声恢复
- 内容语义由具体比赛题目、上位机和下位机双方自行约定
- 只要统一帧壳格式，不同比赛题目可以复用同一套通信基础设施

## 2. 帧格式总览

```
+--------+--------+----------------+--------+--------+
| SOF    | LEN    | PAYLOAD        | CRC16  | EOF    |
+--------+--------+----------------+--------+--------+
| 2字节  | 2字节  | LEN 字节       | 2字节  | 2字节  |
+--------+--------+----------------+--------+--------+
```

总帧长 = 2 + 2 + LEN + 2 + 2 = LEN + 8 字节

## 3. 字段定义

| 字段   | 长度   | 值                | 说明                              |
|--------|--------|-------------------|-----------------------------------|
| SOF    | 2 字节 | `0xA5 0x5A`       | 帧头，固定值                      |
| LEN    | 2 字节 | uint16 小端序     | PAYLOAD 的字节数（不含帧头帧尾等）|
| PAYLOAD| LEN 字节 | 用户自定义      | 协议层不解释内容                  |
| CRC16  | 2 字节 | uint16 小端序     | CRC-16/CCITT-FALSE               |
| EOF    | 2 字节 | `0x0D 0x0A`       | 帧尾，固定值                      |

## 4. 字节序约定

所有多字节字段均为**小端序（Little-Endian）**。

## 5. CRC 计算范围

CRC-16/CCITT-FALSE 的计算范围为 **LEN + PAYLOAD**（不含 SOF 和 EOF）。

算法参数：
- poly = 0x1021
- init = 0xFFFF
- xorout = 0x0000
- reflect in = False
- reflect out = False

测试向量：`crc16_ccitt_false(b"123456789") == 0x29B1`

## 6. PAYLOAD 自定义原则

**PAYLOAD 是完全不透明的 bytes。** 协议层只负责传输，不解释内容。

用户可以自由设计 payload 格式，常见方式见第 9 节。

上下位机只要统一 payload 的私有格式，就能复用同一个帧壳。

## 7. 上位机 Python 发送示例

```python
import struct
from vision_framework.comm.protocol import encode_frame

# 用户自定义 payload（示例：定长 struct）
# msg_id: uint8, x: int16, y: int16, confidence: uint8
payload = struct.pack("<BhhB", 0x10, 320, 240, 95)

# 编码为完整帧
frame = encode_frame(payload)

# 通过串口发送
serial.write(frame)
```

## 8. 下位机 C 解析建议

```c
#include <stdint.h>
#include <string.h>

#define SOF_BYTE1  0xA5
#define SOF_BYTE2  0x5A
#define EOF_BYTE1  0x0D
#define EOF_BYTE2  0x0A
#define MAX_PAYLOAD 1024

typedef enum {
    STATE_SOF1,    // 等待 SOF 第一字节
    STATE_SOF2,    // 等待 SOF 第二字节
    STATE_LEN_L,   // 等待 LEN 低字节
    STATE_LEN_H,   // 等待 LEN 高字节
    STATE_PAYLOAD, // 接收 PAYLOAD
    STATE_CRC_L,   // 等待 CRC 低字节
    STATE_CRC_H,   // 等待 CRC 高字节
    STATE_EOF1,    // 等待 EOF 第一字节
    STATE_EOF2,    // 等待 EOF 第二字节
} parser_state_t;

typedef struct {
    parser_state_t state;
    uint16_t payload_len;
    uint16_t payload_idx;
    uint8_t payload[MAX_PAYLOAD];
    uint16_t crc;
} frame_parser_t;

// 逐字节喂入，返回 1 表示收到完整帧
int frame_parser_feed(frame_parser_t *p, uint8_t byte) {
    switch (p->state) {
    case STATE_SOF1:
        if (byte == SOF_BYTE1) p->state = STATE_SOF2;
        break;
    case STATE_SOF2:
        if (byte == SOF_BYTE2) p->state = STATE_LEN_L;
        else p->state = STATE_SOF1;
        break;
    case STATE_LEN_L:
        p->payload_len = byte;
        p->state = STATE_LEN_H;
        break;
    case STATE_LEN_H:
        p->payload_len |= (uint16_t)byte << 8;
        if (p->payload_len > MAX_PAYLOAD) { p->state = STATE_SOF1; break; }
        p->payload_idx = 0;
        p->state = (p->payload_len > 0) ? STATE_PAYLOAD : STATE_CRC_L;
        break;
    case STATE_PAYLOAD:
        p->payload[p->payload_idx++] = byte;
        if (p->payload_idx >= p->payload_len) p->state = STATE_CRC_L;
        break;
    case STATE_CRC_L:
        p->crc = byte;
        p->state = STATE_CRC_H;
        break;
    case STATE_CRC_H:
        p->crc |= (uint16_t)byte << 8;
        p->state = STATE_EOF1;
        break;
    case STATE_EOF1:
        if (byte == EOF_BYTE1) p->state = STATE_EOF2;
        else p->state = STATE_SOF1;
        break;
    case STATE_EOF2:
        p->state = STATE_SOF1;
        if (byte == EOF_BYTE2) {
            // 校验 CRC（计算 LEN + PAYLOAD）
            // ... 调用 CRC 函数 ...
            return 1; // 完整帧
        }
        break;
    }
    return 0;
}
```

## 9. 常见 payload 设计方式

### 9.1 纯二进制定长结构体

最简单高效的方式，适合固定格式数据。

```python
import struct

# 发送端
payload = struct.pack("<BhhB", msg_id, x, y, confidence)

# 接收端
msg_id, x, y, confidence = struct.unpack("<BhhB", payload)
```

C 端对应：
```c
#pragma pack(push, 1)
typedef struct {
    uint8_t msg_id;
    int16_t x;
    int16_t y;
    uint8_t confidence;
} vision_target_t;
#pragma pack(pop)
```

### 9.2 TLV 格式

适合可变长度、可选字段的场景。

```
+--------+--------+----------------+
| TYPE   | LENGTH | VALUE          |
+--------+--------+----------------+
| 1字节  | 1字节  | LENGTH 字节    |
+--------+--------+----------------+
```

```python
import struct

def encode_tlv(ttype, value):
    return struct.pack("BB", ttype, len(value)) + value

def decode_tlv(data):
    offset = 0
    while offset < len(data):
        ttype = data[offset]
        tlen = data[offset + 1]
        value = data[offset + 2: offset + 2 + tlen]
        yield ttype, value
        offset += 2 + tlen
```

### 9.3 msg_id + payload 格式

第一个字节标识消息类型，后续字节为该消息的数据。

```python
import struct

# 发送
msg_id = 0x10
body = struct.pack("<ff", yaw, pitch)
payload = struct.pack("B", msg_id) + body

# 接收
msg_id = payload[0]
body = payload[1:]
```

### 9.4 文本 JSON/CSV 调试格式

调试阶段可用 JSON，方便阅读。

```python
import json

data = {"x": 320, "y": 240, "conf": 0.95}
payload = json.dumps(data).encode("utf-8")
```

## 10. 半包/粘包/噪声处理状态机

`StreamParser` 实现了以下状态机来处理串口数据的各种情况：

```
                    ┌──────────────────────────────┐
                    │                              │
                    ▼                              │
              ┌──────────┐    找到 SOF             │
    ┌────────│ 寻找 SOF │───────────────┐         │
    │        └──────────┘               │         │
    │ 丢弃噪声字节                       ▼         │
    │                              ┌──────────┐    │
    │                    长度异常 │ 读取 LEN │    │
    │              ┌──────────────│          │    │
    │              │              └──────────┘    │
    │              ▼                    │         │
    │        ┌──────────┐    数据不够   │         │
    │        │ 丢弃 SOF │    ┌─────────┘         │
    │        └──────────┘    │                    │
    │              │         ▼                    │
    │              │   ┌──────────┐               │
    │              │   │ 等待更多 │               │
    │              │   │  数据    │               │
    │              │   └──────────┘               │
    │              │         │                    │
    │              │         │ 数据足够           │
    │              │         ▼                    │
    │              │   ┌──────────┐    EOF 错误   │
    │              │   │ 检查 EOF │───────────┐   │
    │              │   └──────────┘           │   │
    │              │         │ EOF 正确       │   │
    │              │         ▼                │   │
    │              │   ┌──────────┐  CRC 错误 │   │
    │              │   │ 校验 CRC │──────┐    │   │
    │              │   └──────────┘      │    │   │
    │              │         │ CRC 正确  │    │   │
    │              │         ▼           │    │   │
    │              │   ┌──────────┐      │    │   │
    │              │   │ 返回     │      │    │   │
    │              │   │ PAYLOAD  │      │    │   │
    │              │   └──────────┘      │    │   │
    │              │                     │    │   │
    │              └─────────────────────┘    │   │
    │                                         │   │
    └─────────────────────────────────────────┘   │
                                                   │
                                                   │
              ┌────────────────────────────────────┘
              │
              ▼
        跳过当前 SOF，重新寻找下一个 SOF
```

处理能力：
- **半包**：数据不够时等待更多数据
- **粘包**：一次 feed 可以解析出多帧
- **噪声**：跳过 SOF 之前的无效字节
- **CRC 错误**：跳过当前帧，重新同步
- **长度异常**：跳过当前 SOF，重新同步
- **EOF 错误**：跳过当前 SOF，重新同步

## 11. 调试建议

### 发送端调试

```python
from vision_framework.comm.protocol import encode_frame
import struct

payload = struct.pack("<BhhB", 0x10, 320, 240, 95)
frame = encode_frame(payload)
print(f"帧: {frame.hex()}")
print(f"帧长: {len(frame)} 字节")
```

### 接收端调试

```python
from vision_framework.comm.protocol import StreamParser

parser = StreamParser()
data = serial.read(128)
payloads = parser.feed(data)

print(f"接收: {len(payloads)} 帧")
print(f"统计: rx={parser.stats.rx_frames} "
      f"crc_err={parser.stats.crc_errors} "
      f"fps={parser.stats.fps}")
```

### 常见问题

| 现象 | 可能原因 |
|------|----------|
| crc_errors 持续增加 | 上下位机 CRC 算法不一致 |
| sync_losses 持续增加 | 线路噪声或波特率不匹配 |
| 收不到帧 | SOF/EOF 不匹配，检查字节序 |
| 帧率很低 | 波特率不够或 payload 过大 |

## 12. 和旧版 messages.py 的关系

旧版 `comm/messages.py` 定义了固定的消息类型（VISION_TARGET、HEARTBEAT 等）和对应的 payload 格式。

在新框架中：
- **协议层**（`vision_framework/comm/protocol.py`）只负责帧壳，不定义消息类型
- **旧版消息类型**保留在 `comm/messages.py` 中，作为"示例 payload 编解码"
- 新项目可以参考旧版格式，但不受其约束
- 旧版 `comm/` 模块仍然可以正常使用，不影响现有功能

```python
# 旧版用法（仍然可用）
from comm.protocol import encode_packet
from comm.messages import pack_vision_target
frame = encode_packet(MSG_VISION_TARGET, seq=1,
                      payload=pack_vision_target(1, 0, 320, 240, 0, 0, 0.95))

# 新版用法（推荐）
from vision_framework.comm.protocol import encode_frame
import struct
payload = struct.pack("<BhhB", 0x10, 320, 240, 95)
frame = encode_frame(payload)
```
