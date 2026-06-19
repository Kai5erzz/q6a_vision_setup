# 电赛视觉通用框架

一个面向电赛/机器人视觉任务的通用 Python 视觉框架，支持摄像头采集、目标检测、Web 调试、串口通信和用户自定义视觉任务。

## 快速开始

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

# 查看摄像头
bash scripts/list_cameras.sh

# 启动黄色色块检测
bash scripts/start_yellow_block.sh

# 浏览器访问 http://<Q6A_IP>:8094
```

见 `docs/QUICK_START.md`

## 项目结构

```
vision_framework/    # 通用框架核心
apps/                # 具体视觉应用
examples/            # 学习示例
scripts/             # 启动脚本
docs/                # 文档
comm/                # [旧版] 串口通信库
vision_app/          # [旧版] 视觉应用
```

见 `docs/PROJECT_STRUCTURE.md`

## 添加自己的检测器

```python
from vision_framework.detection.base import DetectorBase, DetectionResult

class MyDetector(DetectorBase):
    name = "my_detector"
    def detect(self, frame, timestamp=None):
        return DetectionResult(ok=True, target_x=320, target_y=240, confidence=0.95)
```

见 `docs/ADD_DETECTOR.md`

## 添加自己的串口 payload

```python
import struct
from vision_framework.comm.serial_link import SerialLink

with SerialLink("/dev/ttyUSB0", 115200) as link:
    payload = struct.pack("<BhhB", 0x10, 320, 240, 95)
    link.send_payload(payload)
```

见 `docs/ADD_SERIAL_PACKET.md`

## 通用二进制协议

```
SOF(0xA5 0x5A) + LEN(2B) + PAYLOAD(NB) + CRC16(2B) + EOF(0x0D 0x0A)
```

协议层只负责帧壳，不定义 payload 内容。用户自行约定 payload 格式。

见 `docs/PROTOCOL.md`

## 文档

| 文档 | 说明 |
|------|------|
| `docs/QUICK_START.md` | 快速开始 |
| `docs/PROJECT_STRUCTURE.md` | 项目结构说明 |
| `docs/ADD_DETECTOR.md` | 如何添加检测器 |
| `docs/ADD_SERIAL_PACKET.md` | 如何添加串口 payload |
| `docs/ADD_WEB_PANEL.md` | 如何添加 Web 调试界面 |
| `docs/PROTOCOL.md` | 通用二进制协议说明 |
| `docs/CAMERA_GUIDE.md` | 摄像头配置指南 |
| `docs/MIGRATION.md` | 从旧版迁移指南 |

## 运行测试

```bash
python -m pytest tests/test_comm_protocol.py -v      # 旧版协议测试
python -m pytest tests/test_stream_parser.py -v       # 新框架协议测试
python -m pytest tests/test_payload_examples.py -v    # Payload 示例测试
```

## 依赖

- Python 3.10+, OpenCV, NumPy, PySerial, PyYAML, Flask
- ultralytics (YOLO，可选), qai_appbuilder (NPU，可选)
