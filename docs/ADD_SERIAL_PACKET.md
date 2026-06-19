# 如何添加自定义串口 payload

## 解决什么问题

当你需要定义自己的串口通信数据格式时，按照本指南设计 payload 并通过框架发送/接收。

**重要：外层帧壳由框架统一，payload 内容由用户自行定义。**

## 方式 A：定长 struct（推荐）

最简单高效的方式，适合固定格式数据。

### Python 发送端

```python
import struct
from vision_framework.comm.serial_link import SerialLink

# 用户自定义 payload:
#   msg_id:     uint8   (1字节)
#   x:          int16   (2字节)
#   y:          int16   (2字节)
#   confidence: uint8   (1字节, 0~100)
# 总计: 6 字节

with SerialLink("/dev/ttyMSM0", 115200) as link:
    x, y, confidence = 320, 240, 95
    payload = struct.pack("<BhhB", 0x10, x, y, confidence)
    link.send_payload(payload)
```

### C 接收端建议

```c
#pragma pack(push, 1)
typedef struct {
    uint8_t msg_id;
    int16_t x;
    int16_t y;
    uint8_t confidence;
} vision_target_payload_t;
#pragma pack(pop)

// 解析
vision_target_payload_t *p = (vision_target_payload_t *)payload_buf;
int16_t x = p->x;
int16_t y = p->y;
```

## 方式 B：msg_id + payload

第一个字节标识消息类型，后续字节为该消息的数据。

```python
import struct

msg_id = 0x20  # 云台控制命令
yaw, pitch = 45.0, -15.0
body = struct.pack("<ff", yaw, pitch)
payload = struct.pack("B", msg_id) + body
```

C 端：
```c
uint8_t msg_id = payload[0];
switch (msg_id) {
case 0x20: // 云台控制
    float yaw, pitch;
    memcpy(&yaw, payload + 1, 4);
    memcpy(&pitch, payload + 5, 4);
    break;
}
```

## 方式 C：TLV 格式

适合可变长度、可选字段的场景。

```python
import struct

def encode_tlv(ttype, value):
    """编码一个 TLV 项。"""
    return struct.pack("BB", ttype, len(value)) + value

# 构造 payload
tlv = b""
tlv += encode_tlv(0x01, struct.pack("<hh", 320, 240))  # 坐标
tlv += encode_tlv(0x02, struct.pack("<f", 0.95))        # 置信度
tlv += encode_tlv(0x03, b"tracking")                    # 模式

link.send_payload(tlv)
```

## 方式 D：调试用 JSON

调试阶段可用 JSON，方便阅读。

```python
import json

data = {"x": 320, "y": 240, "conf": 0.95, "mode": "tracking"}
payload = json.dumps(data).encode("utf-8")
link.send_payload(payload)
```

## 接收端接口

### Python 接收

```python
from vision_framework.comm.serial_link import SerialLink

with SerialLink("/dev/ttyUSB0", 115200) as link:
    while True:
        payloads = link.read_payloads()
        for payload in payloads:
            # payload 是原始 bytes，用户自行解析
            if len(payload) >= 6:
                msg_id, x, y, conf = struct.unpack_from("<BhhB", payload)
                print(f"msg=0x{msg_id:02X} x={x} y={y} conf={conf}")
```

### 使用 StreamParser 直接接收

```python
from vision_framework.comm.protocol import StreamParser

parser = StreamParser()

while True:
    data = serial.read(128)
    payloads = parser.feed(data)
    for payload in payloads:
        handle_payload(payload)
```

注意：`parser.feed()` 返回的是 payload 列表，不是强制解析后的消息对象。

## 完整发送/接收示例

见：
- `examples/minimal_serial_send.py`
- `examples/minimal_serial_recv.py`
- `examples/custom_payload_protocol.py`

## 常见错误

| 错误 | 原因 | 解决 |
|------|------|------|
| 收不到数据 | 串口未打开或波特率不匹配 | 检查串口设备和波特率 |
| CRC 错误 | 上下位机 CRC 算法不一致 | 确认都用 CRC-16/CCITT-FALSE |
| payload 乱码 | struct 格式不匹配 | 确认 `<` (小端序) 和字节数 |
| 帧率太低 | payload 过大或波特率不够 | 减小 payload 或提高波特率 |

## 调试方法

1. **十六进制查看**：
   ```bash
   python examples/minimal_serial_recv.py --port /dev/ttyUSB0 --hex
   ```

2. **查看统计信息**：
   ```python
   stats = link.stats
   print(f"rx={stats.rx_frames} crc_err={stats.crc_errors} fps={stats.fps}")
   ```

3. **环回测试**：
   ```bash
   # 发送端
   python examples/minimal_serial_send.py --port /dev/ttyUSB0
   # 接收端（另一个终端）
   python examples/minimal_serial_recv.py --port /dev/ttyUSB1
   ```
