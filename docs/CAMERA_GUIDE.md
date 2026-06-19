# 摄像头配置指南

## 解决什么问题

本指南说明如何配置摄像头，包括自动检测、高帧率模式和常见问题排查。

## 自动检测摄像头

```python
from vision_framework.camera.camera_utils import auto_detect_camera

# 自动扫描 /dev/video0-9
device, name = auto_detect_camera()
print(f"检测到: {device} ({name})")
```

## 打开摄像头

```python
from vision_framework.camera.camera_utils import open_camera

cap, dev, name, w, h, fps = open_camera(
    device="/dev/video2",  # None = 自动检测
    fourcc="MJPG",
    width=640,
    height=480,
    fps=30,
)
```

## 高帧率模式

```bash
# 查看摄像头支持的所有模式
bash scripts/list_highspeed_camera_modes.sh

# 或用 Python
python vision_framework/camera/highspeed_camera.py --scan
```

### 常见高帧率模式

| 分辨率 | 格式 | 帧率 | 用途 |
|--------|------|------|------|
| 640x480 | MJPG | 200fps | E2025 靶纸检测 |
| 640x480 | MJPG | 400fps | 高速追踪 |
| 1280x720 | MJPG | 60fps | NPU YOLO 清晰模式 |

## 摄像头配置文件

配置文件位于 `config/camera_profiles.yaml`：

```yaml
yolo_clear:
  description: 高清晰度 NPU YOLO 模式
  width: 1280
  height: 720
  fourcc: MJPG
  fps: 60

e2025_fast:
  description: 低延迟 E2025 传统视觉模式
  width: 640
  height: 480
  fourcc: MJPG
  fps: 200
```

## 环境变量覆盖

```bash
export Q6A_CAMERA_DEVICE=/dev/video2
export Q6A_CAMERA_WIDTH=640
export Q6A_CAMERA_HEIGHT=480
export Q6A_CAMERA_FOURCC=MJPG
export Q6A_CAMERA_FPS=200
```

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 打不开摄像头 | 设备路径错误 | `ls /dev/video*` 检查 |
| 帧率很低 | 格式不对 | 用 MJPG 而不是 YUYV |
| 画面模糊 | 分辨率太低 | 用 1280x720 |
| 有延迟 | 缓冲区积压 | 用 `cap.read()` 丢弃旧帧 |
