# 从旧版迁移到新框架

## 概述

本项目从"单次项目"整理为"通用框架"。旧版代码仍然可以正常使用，
新版框架提供了更清晰的结构和更好的可扩展性。

## 新旧对照

| 旧版 | 新版 | 说明 |
|------|------|------|
| `comm/protocol.py` | `vision_framework/comm/protocol.py` | 帧格式不同 |
| `comm/messages.py` | 无对应（用户自行定义） | payload 不再强制 |
| `comm/serial_link.py` | `vision_framework/comm/serial_link.py` | 接口兼容 |
| `vision_app/detectors.py` | `vision_framework/detection/` | 按文件拆分 |
| `vision_app/web_*.py` | `vision_framework/web/` + `apps/` | 通用组件 + 应用 |

## 协议变化

旧版帧格式：
```
SOF(0xAA 0x55) + VERSION + MSG_ID + SEQ + FLAGS + LEN + PAYLOAD + CRC16
```

新版帧格式：
```
SOF(0xA5 0x5A) + LEN + PAYLOAD + CRC16 + EOF(0x0D 0x0A)
```

**两套协议不兼容。** 如果需要同时使用，可以通过不同的串口或不同的帧头区分。

## 迁移步骤

### 1. 检测器迁移

旧版：
```python
from vision_app.detectors import YellowBlockDetector
detector = YellowBlockDetector()
results = detector.detect(frame)
# results 是 list[dict]
```

新版：
```python
from vision_framework.detection.yellow_block import YellowBlockDetector
detector = YellowBlockDetector()
result = detector.detect(frame)
# result 是 DetectionResult
```

### 2. 串口通信迁移

旧版：
```python
from comm.serial_link import SerialLink
from comm.messages import pack_vision_target, MSG_VISION_TARGET

with SerialLink("/dev/ttyUSB0", 115200) as link:
    payload = pack_vision_target(1, 0, 320, 240, 0, 0, 0.95)
    link.send_packet(MSG_VISION_TARGET, payload)
```

新版：
```python
from vision_framework.comm.serial_link import SerialLink
import struct

with SerialLink("/dev/ttyUSB0", 115200) as link:
    # 用户自行定义 payload 格式
    payload = struct.pack("<BhhB", 0x10, 320, 240, 95)
    link.send_payload(payload)
```

### 3. 保留旧版入口

旧版脚本仍然可以运行：
```bash
# 这些脚本不受影响
python scripts/yellow_tracker_serial_hs.py
python scripts/track_packet_receiver.py
python tools/send_comm_demo.py
python tools/recv_comm_demo.py
```

## 兼容性

- 旧版 `comm/` 模块完全保留，不受影响
- 旧版 `vision_app/` 完全保留，不受影响
- 旧版脚本和测试继续可用
- 新版框架是独立的 `vision_framework/` 包，与旧版共存
