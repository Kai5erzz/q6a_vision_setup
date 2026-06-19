# 电赛视觉通用框架

一个面向电赛/机器人视觉任务的通用 Python 视觉框架。

## 功能特性

1. **摄像头自动检测与高帧率采集** — 支持 V4L2 设备自动扫描，MJPG/YUYV 格式，高帧率模式
2. **多种视觉检测器插件** — HSV 色块、黄色色块、YOLO、ArUco、AprilTag，支持用户自定义
3. **Web 调试预览** — Flask MJPEG 流，实时参数调节，JSON API
4. **串口二进制通信** — 通用帧壳协议，半包/粘包/噪声恢复，CRC-16 校验
5. **用户快速扩展** — 模板化的检测器、串口 payload、Web 面板添加流程
6. **跨平台** — 支持 Radxa Dragon Q6A、Jetson、x86 Linux

## 快速开始

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

# 查看摄像头
bash scripts/list_cameras.sh

# 启动黄色色块检测
bash scripts/start_yellow_block.sh

# 浏览器访问
# http://<Q6A_IP>:8094
```

详细说明见 `docs/QUICK_START.md`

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

详细说明见 `docs/PROJECT_STRUCTURE.md`

## 添加自己的检测器

```python
from vision_framework.detection.base import DetectorBase, DetectionResult

class MyDetector(DetectorBase):
    name = "my_detector"

    def detect(self, frame, timestamp=None):
        # 你的检测逻辑
        return DetectionResult(ok=True, target_x=320, target_y=240, confidence=0.95)
```

详细说明见 `docs/ADD_DETECTOR.md`

## 通用二进制协议

帧格式：
```
SOF(0xA5 0x5A) + LEN(2B) + PAYLOAD(NB) + CRC16(2B) + EOF(0x0D 0x0A)
```

协议层只负责帧壳，不定义 payload 内容。用户自行约定 payload 格式。

详细说明见 `docs/PROTOCOL.md`

## 文档目录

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
python -m pytest tests/test_comm_protocol.py -v
python -m pytest tests/test_stream_parser.py -v
```

## 依赖

- Python 3.10+
- OpenCV (cv2)
- NumPy
- PySerial
- PyYAML
- Flask (Web 预览)
- ultralytics (YOLO，可选)
- qai_appbuilder (NPU，可选)

## 系统信息

- 硬件：Radxa Dragon Q6A (QCS6490)
- 系统：Ubuntu 24.04
- Python：3.12.3
