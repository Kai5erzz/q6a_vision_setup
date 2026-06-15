# Q6A Vision Gimbal Setup

Radxa Dragon Q6A (QCS6490) 视觉识别开发环境，用于机器人云台目标检测系统。

## 系统信息

| 项目 | 值 |
|------|-----|
| 板子 | Radxa Dragon Q6A |
| SoC | Qualcomm QCS6490 |
| 架构 | aarch64 |
| OS | Ubuntu 24.04.4 LTS (Noble Numbat) |
| 内核 | 6.18.2-3-qcom |
| Python | 3.12.3 |
| 系统 OpenCV | 4.6.0 |
| venv OpenCV | 4.13.0 |
| 摄像头 | 1080P USB Camera at /dev/video2 |
| 视频设备 | video0/1=USB摄像头, video2/3=Venus编码/解码器 |

## 目录结构

```
~/q6a_vision_setup/
├── scripts/                  # 实用脚本
│   ├── activate_env.sh       # 激活 Python 虚拟环境
│   ├── list_cameras.sh       # 列出摄像头设备
│   ├── can_setup.sh          # CAN 总线配置
│   ├── npu_check.sh          # NPU / FastRPC 检查
│   ├── deep_npu_diag.sh      # 深度 NPU 诊断
│   ├── qai_check.sh          # QNN / QAI AppBuilder 检查
│   ├── run_all_checks.sh     # 一键运行所有检查
│   ├── gst_camera_test.sh    # GStreamer 摄像头测试
│   └── run_vision_env_checks.sh  # 一键视觉环境检查
├── tests/                    # 测试脚本
│   ├── camera_test.py        # 摄像头测试
│   ├── opencv_check.py       # OpenCV 验证
│   ├── onnxruntime_check.py  # ONNX Runtime 检查
│   └── can_test.md           # CAN 测试指南
├── vision_app/               # 视觉应用
│   ├── camera_utils.py       # 摄像头工具函数
│   ├── detectors.py          # 共享检测器类
│   ├── vision_main.py        # 主视觉程序
│   ├── aruco_test.py         # ArUco 检测
│   ├── apriltag_test.py      # AprilTag 检测
│   ├── yolo_cpu_test.py      # YOLOv8 CPU 测试
│   ├── web_preview.py        # MJPEG Web 预览
│   └── web_debug_panel.py    # Web 视觉调试面板
├── tools/                    # 工具脚本
│   ├── generate_aruco.py     # ArUco 生成
│   ├── capture_calib_images.py  # 标定图片采集
│   ├── calibrate_camera.py   # 相机标定
│   └── capture_dataset.py    # 数据集采集
├── logs/                     # 日志和测试输出
├── calib_images/             # 标定图片目录
├── dataset/raw/              # 数据集目录
├── npu/                      # NPU / QAIRT 工作目录
│   ├── logs/                 # NPU 测试日志
│   ├── models/               # NPU 模型文件
│   └── ai-engine-direct-helper/  # QAI AppBuilder 仓库
├── docs/                     # 文档
│   └── README.md             # 本文件
├── models/                   # 模型文件（后续使用）
└── venv/                     # Python 虚拟环境
```

## 1. 激活 Python 环境

```bash
source ~/q6a_vision_setup/scripts/activate_env.sh
```

验证：
```bash
python3 -c "import cv2; import numpy; print('OK')"
```

### 已安装的 Python 包

- numpy
- opencv-python (4.13.0)
- scipy
- scikit-image
- Pillow
- flask
- flask-cors
- imutils
- onnx
- onnxruntime (1.26.0)
- ultralytics (8.4.66)
- pupil-apriltags (1.0.4)
- qrcode
- pyzbar
- pyserial
- pyyaml
- matplotlib
- tqdm

## 2. 测试摄像头

### 列出所有摄像头

```bash
bash ~/q6a_vision_setup/scripts/list_cameras.sh
```

### 运行摄像头测试

```bash
# 自动识别摄像头 + 测试（300帧测FPS，默认 MJPG 1280x720@30）
python3 ~/q6a_vision_setup/tests/camera_test.py

# 指定设备
python3 ~/q6a_vision_setup/tests/camera_test.py --device /dev/video0 --fourcc MJPG --width 1280 --height 720 --fps 30

# 保存测试帧
python3 ~/q6a_vision_setup/tests/camera_test.py --save
```

> **摄像头设备说明**（以 `v4l2-ctl --list-devices` 实测为准）：
> - `/dev/video0` 或 `/dev/video1` — USB 摄像头（1080P USB Camera）
> - `/dev/video2` — Venus 硬件编码器（非摄像头）
> - `/dev/video3` — Venus 硬件解码器（非摄像头）
>
> **实测帧率**：
> - 640x480 YUYV：约 29.7 FPS
> - 1280x720 YUYV：约 13 FPS
> - 1920x1080 MJPG：30 FPS
>
> **若要 720p/1080p 达到 30FPS，必须强制 `--fourcc MJPG`。**

保存的帧位于：`~/q6a_vision_setup/logs/camera_frame.jpg`

## 3. 测试 OpenCV

```bash
python3 ~/q6a_vision_setup/tests/opencv_check.py
```

输出测试图像：`~/q6a_vision_setup/logs/opencv_test.jpg`

## 4. 测试 CAN 总线

### 配置 CAN 接口

```bash
bash ~/q6a_vision_setup/scripts/can_setup.sh can0 1000000
```

### 测试收发

```bash
# 监听
candump can0

# 发送测试帧
cansend can0 123#1122334455667788
```

详细测试方法见：[tests/can_test.md](../tests/can_test.md)

> **注意**：Q6A 需要外接 CAN 收发器（如 TJA1050、SN65HVD230），并正确配置设备树。

## 5. 测试 NPU

```bash
bash ~/q6a_vision_setup/scripts/npu_check.sh
```

检查日志：`~/q6a_vision_setup/logs/npu_check.txt`

Q6A 的 NPU (Hexagon DSP) 通过 FastRPC 通信。已安装：
- fastrpc 1.0.3-1
- libcdsprpc1 1.0.3-1

## 5b. 深度 NPU 诊断

```bash
bash ~/q6a_vision_setup/scripts/deep_npu_diag.sh
```

检查项目：
- `/dev/fastrpc*` 设备节点
- `/usr/lib/dsp` 目录及库文件
- `fastrpc` / `fastrpc-test` / `libcdsprpc1` 包状态
- `qcom-qnn-sdk-v68` / `qcom-genie-sdk-v68` 包状态
- Radxa apt 源配置
- 当前镜像版本
- 内核模块（fastrpc/adsp/cdsp）
- remoteproc 状态

检查日志：`~/q6a_vision_setup/logs/deep_npu_diag.txt`

## 6. 测试 QAI AppBuilder

```bash
bash ~/q6a_vision_setup/scripts/qai_check.sh
```

检查日志：`~/q6a_vision_setup/logs/qai_check.txt`

如果 `qai_appbuilder` 未安装，按照 Radxa 官方文档安装对应 Python 版本的 wheel。

## 7. 运行视觉程序

### 摄像头自动识别

程序启动时会自动扫描 `/dev/video0` 到 `/dev/video9`，选择最佳 USB 摄像头。
设备号可能因内核加载顺序而变化，**推荐使用自动识别**，无需手动指定 `--device`。

选择优先级：名称包含 "USB Camera" / "1080P" / "UVC" / "Camera" 的设备优先。

### 颜色检测器（ColorBlobDetector）

默认使用 HSV 颜色检测器，适合云台闭环调试：

```bash
# 激活环境
source ~/q6a_vision_setup/scripts/activate_env.sh

# 自动识别摄像头 + 红色目标检测
python3 ~/q6a_vision_setup/vision_app/vision_main.py \
    --detector color \
    --fourcc MJPG \
    --width 1280 --height 720 --fps 30

# 指定 HSV 阈值（蓝色目标示例）
python3 ~/q6a_vision_setup/vision_app/vision_main.py \
    --detector color \
    --h-min 100 --h-max 130 \
    --s-min 80 --s-max 255 \
    --v-min 80 --v-max 255

# 带调试窗口
python3 ~/q6a_vision_setup/vision_app/vision_main.py \
    --detector color \
    --show --show-mask

# 通过串口输出到 STM32
python3 ~/q6a_vision_setup/vision_app/vision_main.py \
    --detector color \
    --serial /dev/ttyUSB0 \
    --baud 115200 \
    --send-rate 30

# 无显示环境（headless）
python3 ~/q6a_vision_setup/vision_app/vision_main.py \
    --detector color \
    --fourcc MJPG \
    --no-camera-display-info
```

### HSV 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--h-min` | `0` | 色相下限（0-179） |
| `--h-max` | `10` | 色相上限（红色默认 0-10，自动处理 0/180 环绕） |
| `--s-min` | `120` | 饱和度下限（0-255） |
| `--s-max` | `255` | 饱和度上限 |
| `--v-min` | `100` | 明度下限（0-255） |
| `--v-max` | `255` | 明度上限 |
| `--min-area` | `200` | 最小轮廓面积（像素） |

**常见目标颜色 HSV 范围参考**：

| 颜色 | H 范围 | S 范围 | V 范围 |
|------|--------|--------|--------|
| 红色 | 0-10 或 170-180 | 120-255 | 100-255 |
| 蓝色 | 100-130 | 80-255 | 80-255 |
| 绿色 | 35-85 | 80-255 | 80-255 |
| 黄色 | 20-35 | 120-255 | 100-255 |

### 占位检测器（调试用）

```bash
python3 ~/q6a_vision_setup/vision_app/vision_main.py --detector placeholder
```

### 全部参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | 自动识别 | 摄像头设备（不指定则自动扫描） |
| `--auto-device` | 启用 | 启用自动识别 |
| `--no-auto-device` | - | 禁用自动识别，必须指定 --device |
| `--fourcc` | `MJPG` | 像素格式（MJPG/YUYV/NV12等） |
| `--width` | `1280` | 帧宽度 |
| `--height` | `720` | 帧高度 |
| `--fps` | `30` | 目标帧率 |
| `--detector` | `color` | 检测器类型（placeholder/color） |
| `--show` | - | 显示实时预览（目标框+信息） |
| `--show-mask` | - | 显示 HSV mask 窗口 |
| `--resize-width` | `640` | 检测用 resize 宽度 |
| `--resize-height` | `360` | 检测用 resize 高度 |
| `--min-area` | `200` | 最小轮廓面积 |
| `--no-camera-display-info` | - | 关闭冗余摄像头参数打印 |
| `--serial` | 无 | 串口设备，如 `/dev/ttyUSB0` |
| `--baud` | `115200` | 串口波特率 |
| `--send-rate` | `30` | 串口发送频率（Hz） |

启动时会打印实际 FOURCC、实际分辨率和实际 FPS。
串口打开失败时只打印 warning 并继续 stdout 输出，不退出程序。

每秒输出一次性能统计：
```
[PERF] fps=29.8 detect_ms=2.1 loop_ms=4.5 serial_ok=True
```

### 串口协议格式

Q6A → STM32 串口输出格式：

```
$VT,<seq>,<cx>,<cy>,<err_x>,<err_y>,<conf>,<status>,<checksum>\n
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `$` | 固定 | 帧头 |
| `VT` | 固定 | 协议标识 |
| `seq` | uint16 | 序列号 0-65535 循环 |
| `cx` | float | 目标中心 X（原图坐标，1位小数） |
| `cy` | float | 目标中心 Y（原图坐标，1位小数） |
| `err_x` | float | X 偏差 = cx - width/2（1位小数） |
| `err_y` | float | Y 偏差 = cy - height/2（1位小数） |
| `conf` | float | 置信度 0.000-1.000（3位小数） |
| `status` | string | `OK` 或 `LOST` |
| `checksum` | hex | 从 `VT` 到 `status` 所有字符的 XOR，2位大写十六进制 |

**示例**：
```
$VT,12,640.0,360.0,0.0,0.0,1.000,OK,5A
```

**checksum 计算**：对 `$` 后、逗号前的 payload 字符逐字节 XOR，输出两位大写 hex。
例如 payload = `VT,12,640.0,360.0,0.0,0.0,1.000,OK`，计算所有字符的 XOR 值。

### STM32 端解析建议

```c
// 伪代码：STM32 串口接收解析
typedef struct {
    uint16_t seq;
    float cx, cy;
    float err_x, err_y;
    float conf;
    uint8_t status;  // 1=OK, 0=LOST
} VT_Target;

// 1. 串口接收缓冲区搜索 "$VT,"
// 2. 按逗号分割字段
// 3. 验证 checksum（XOR 校验）
// 4. 解析到 VT_Target 结构体
// 5. 用 err_x/err_y 做 PID 跟踪
// 6. status=LOST 时保持上一次目标或回中
```

### 当前阶段完成情况

- [x] MJPG 1280x720@30 摄像头输入
- [x] 摄像头自动识别
- [x] OpenCV 基础检测（ColorBlobDetector）
- [x] 串口目标输出（带 checksum）
- [x] 性能统计（FPS/detect_ms/loop_ms）
- [ ] NPU / QAI AppBuilder 推理（后续阶段）
- [ ] YOLOv8 模型集成（后续阶段）
- [ ] CAN 总线输出

## 8. 一键运行所有检查

```bash
bash ~/q6a_vision_setup/scripts/run_all_checks.sh
```

所有结果保存到 `~/q6a_vision_setup/logs/`。

## 9. 后续接入 YOLOv8-det / QAI AppBuilder

### 方案 A：YOLOv8 CPU 验证版

> **注意**：此方案仅用于功能验证，不推荐作为最终实时方案。
> 最终实时方案优先使用 QAI AppBuilder / QNN / NPU 加速。

```bash
# 在 venv 中安装
pip install ultralytics

# 在 vision_main.py 中替换 PlaceholderDetector：
from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # 或自定义训练的模型
results = model(frame)
```

### 方案 B：QAI AppBuilder（NPU 加速）

```bash
# 安装 QAI AppBuilder（参考 Radxa 官方文档）
pip install qai_appbuilder-<version>-cp312-cp312-linux_aarch64.whl

# 设置环境变量
export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu

# 在 vision_main.py 中使用 QAI 推理
```

### 方案 C：ONNX Runtime + QNN EP

```bash
pip install onnxruntime-qnn  # 如果可用
```

## 10. 云台系统推荐分工

```
┌─────────────────────────────────────────────────┐
│                  系统架构                         │
├─────────────────────────────────────────────────┤
│                                                  │
│  ┌──────────┐    CAN/UART    ┌──────────────┐   │
│  │  Q6A     │ ──────────────→│   STM32      │   │
│  │  视觉识别 │  target_x/y   │  电机控制     │   │
│  │  目标检测 │  confidence   │  4310 yaw    │   │
│  │  偏差计算 │  bbox         │  2804 pitch  │   │
│  └──────────┘               │  限位保护     │   │
│       ↑                     │  回中逻辑     │   │
│       │                     └──────────────┘   │
│   摄像头直连                                  │
│   (不过滑环)                                   │
│                                                  │
│  滑环只过：电源 + GND + CAN                      │
│  滑环不过：USB 视频                               │
└─────────────────────────────────────────────────┘
```

### Q6A 职责
- 视觉识别（目标检测、跟踪）
- 输出：target_x, target_y, confidence, bbox
- 通过 CAN/UART/UDP 发送给 STM32

### STM32 职责
- 4310 yaw 电机实时控制
- 2804 pitch 电机实时控制
- 限位保护
- 回中逻辑
- 接收 Q6A 视觉目标，执行 PID 跟踪

### 滑环
- 只过电源、GND、CAN 信号
- 不走 USB 视频（摄像头直连 Q6A）

## 11. 当前未完成事项

- [ ] CAN 设备树配置（需确认 Q6A GPIO CAN 引脚映射）
- [ ] 外接 CAN 收发器硬件连接
- [ ] fastrpc-test 安装验证
- [ ] QNN SDK v68 安装
- [ ] QAI AppBuilder Python 包安装
- [ ] YOLOv8-det 模型集成
- [ ] STM32 CAN 协议定义和实现
- [ ] 云台 PID 参数调试
- [ ] 目标跟踪算法（如 KCF、SORT）

## 12. 视觉开发环境

本章节涵盖云台未装配阶段的视觉开发、调试、标定、数据采集和远程预览环境。

### 已安装的系统包

```bash
# 核心工具
python3-opencv libopencv-dev ffmpeg v4l-utils

# GStreamer
gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
gstreamer1.0-plugins-bad gstreamer1.0-libav

# 图像处理库
libzbar0 libjpeg-dev libpng-dev
```

### 已安装的 Python 包（venv）

| 包名 | 版本 | 用途 |
|------|------|------|
| opencv-python | 4.13.0 | 图像处理核心 |
| numpy | 2.4.6 | 数值计算 |
| scipy | 1.17.1 | 科学计算 |
| scikit-image | 0.26.0 | 图像处理算法 |
| Pillow | 12.2.0 | 图像IO |
| flask | 3.1.3 | Web服务 |
| flask-cors | 6.0.5 | 跨域支持 |
| imutils | 0.5.4 | OpenCV便利函数 |
| onnx | 1.21.0 | ONNX模型格式 |
| onnxruntime | 1.26.0 | ONNX推理引擎 |
| ultralytics | 8.4.66 | YOLOv8 |
| pupil-apriltags | 1.0.4.post11 | AprilTag检测 |
| qrcode | installed | 二维码生成 |
| pyzbar | 0.1.9 | 二维码/条码解码 |
| torch | 2.12.0 | PyTorch (ultralytics依赖) |

---

## 13. ArUco Marker 生成与检测

### 生成 ArUco Marker

```bash
# 生成默认 marker (ID=0, DICT_4X4_50, 600px)
python3 ~/q6a_vision_setup/tools/generate_aruco.py

# 指定参数
python3 ~/q6a_vision_setup/tools/generate_aruco.py --id 1 --dict DICT_4X4_50 --size 800

# 输出位置
ls ~/q6a_vision_setup/logs/aruco_*.png
```

### 检测 ArUco Marker

```bash
# 自动识别摄像头 + 检测
python3 ~/q6a_vision_setup/vision_app/aruco_test.py

# 显示预览
python3 ~/q6a_vision_setup/vision_app/aruco_test.py --show

# 保存检测结果图
python3 ~/q6a_vision_setup/vision_app/aruco_test.py --save

# 指定字典
python3 ~/q6a_vision_setup/vision_app/aruco_test.py --dict DICT_6X6_100 --show
```

**输出格式**：
```
ARUCO id=0 cx=640.0 cy=360.0 corners=[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
```

---

## 14. AprilTag 检测

```bash
# 自动识别摄像头 + 检测 (默认 tag36h11)
python3 ~/q6a_vision_setup/vision_app/apriltag_test.py

# 显示预览
python3 ~/q6a_vision_setup/vision_app/apriltag_test.py --show

# 保存检测结果
python3 ~/q6a_vision_setup/vision_app/apriltag_test.py --save
```

**输出格式**：
```
APRILTAG id=0 cx=640.0 cy=360.0 margin=85.23
```

**依赖**：需要安装 `pupil-apriltags` 或 `apriltag`。

---

## 15. ONNX Runtime CPU 验证

```bash
python3 ~/q6a_vision_setup/tests/onnxruntime_check.py
```

**输出**：
```
onnxruntime version: 1.26.0
Available Execution Providers:
  [OK] CPUExecutionProvider
```

**检查日志**：`~/q6a_vision_setup/logs/onnxruntime_check.txt`

> **注意**：当前阶段只要求 CPUExecutionProvider 可用。
> QNNExecutionProvider 为后续阶段目标。

---

## 16. YOLOv8 CPU 验证版

> ⚠️ **重要提示**：YOLOv8 CPU 仅用于功能验证，不推荐作为最终实时方案。
> 最终实时方案优先使用 QAI AppBuilder / QNN / NPU 加速。

```bash
# 自动识别摄像头 + YOLOv8 推理（默认 yolov8n.pt, imgsz=320）
python3 ~/q6a_vision_setup/vision_app/yolo_cpu_test.py

# 指定模型和参数
python3 ~/q6a_vision_setup/vision_app/yolo_cpu_test.py \
    --model yolov8n.pt \
    --imgsz 320 \
    --show \
    --frames 50

# 保存检测结果
python3 ~/q6a_vision_setup/vision_app/yolo_cpu_test.py --save
```

**性能指标**：
```
[PERF] frame=10 capture_fps=29.8 infer_ms=150.2 loop_fps=6.1 detections=3
```

**输出文件**：`~/q6a_vision_setup/logs/yolo_cpu_detect.jpg`

---

## 17. 相机标定流程

### 步骤 1：采集标定图片

```bash
# 手动模式（按 's' 保存，'q' 退出）
python3 ~/q6a_vision_setup/tools/capture_calib_images.py --show

# 自动模式（每2秒保存一张，共30张）
python3 ~/q6a_vision_setup/tools/capture_calib_images.py \
    --interval 2.0 \
    --count 30

# 输出目录
ls ~/q6a_vision_setup/calib_images/
```

**拍摄建议**：
- 使用 9x6 棋盘格（内角点）
- 从不同角度和距离拍摄
- 确保棋盘格在画面中完整可见
- 至少拍摄 15-20 张

### 步骤 2：运行标定

```bash
# 默认参数（9x6棋盘格，25mm方格）
python3 ~/q6a_vision_setup/tools/calibrate_camera.py

# 指定参数
python3 ~/q6a_vision_setup/tools/calibrate_camera.py \
    --cols 9 \
    --rows 6 \
    --square-size 25.0

# 输出文件
cat ~/q6a_vision_setup/logs/camera_calib.yaml
```

**输出内容**：
- camera_matrix (3x3)
- distortion_coefficients
- reprojection_error

---

## 18. 数据集采集流程

```bash
# 默认采集（每秒1张，共50张）
python3 ~/q6a_vision_setup/tools/capture_dataset.py \
    --label red_target \
    --count 100 \
    --interval 0.5

# 显示预览
python3 ~/q6a_vision_setup/tools/capture_dataset.py \
    --label blue_target \
    --count 50 \
    --show

# 输出目录结构
# ~/q6a_vision_setup/dataset/raw/
#   ├── metadata.csv
#   ├── red_target/
#   │   ├── red_target_20260613_143000_0001.jpg
#   │   └── ...
#   └── blue_target/
#       └── ...
```

**metadata.csv 字段**：
```csv
filename,timestamp,label,width,height,device,fourcc
red_target_20260613_143000_0001.jpg,20260613_143000_123456,red_target,1280,720,/dev/video0,MJPG
```

---

## 19. GStreamer 摄像头测试

```bash
# 运行完整测试
bash ~/q6a_vision_setup/scripts/gst_camera_test.sh

# 指定设备和参数
bash ~/q6a_vision_setup/scripts/gst_camera_test.sh /dev/video0 1280 720 30 MJPG

# 查看日志
cat ~/q6a_vision_setup/logs/gst_camera_test.txt
```

**测试内容**：
- GStreamer 版本
- V4L2 设备列表
- 设备支持的格式
- 管道连通性测试

---

## 20. MJPEG Web 预览

```bash
# 启动 Web 预览服务（默认端口 8080）
python3 ~/q6a_vision_setup/vision_app/web_preview.py

# 指定端口
python3 ~/q6a_vision_setup/vision_app/web_preview.py --port 9090

# 指定设备
python3 ~/q6a_vision_setup/vision_app/web_preview.py --device /dev/video0
```

**访问地址**：
- 主页面：`http://<Q6A-IP>:8080/`
- MJPEG 流：`http://<Q6A-IP>:8080/stream`

**页面显示**：
- 实时视频画面
- 当前 FPS
- 设备信息
- 分辨率
- 运行时长

---

## 20b. Web Debug Panel 视觉调试面板

Web Debug Panel 是基于浏览器的视觉调试工具，支持实时视频、HSV 网页调参、截图采集和 API 接口。

### 为什么推荐 Web 调试

- **无需远程桌面**：只开浏览器即可查看实时画面
- **多设备同时查看**：手机、平板、电脑均可访问
- **HSV 实时调参**：拖动滑条立即生效，无需重启
- **数据采集便捷**：一键截图、录制数据集
- **API 可编程**：自动化测试脚本可直接调用 REST API

### 启动

```bash
source ~/q6a_vision_setup/scripts/activate_env.sh

# 默认启动（颜色检测器，自动识别摄像头）
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py

# 指定参数
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --host 0.0.0.0 \
  --port 8080 \
  --detector color \
  --fourcc MJPG \
  --width 1280 \
  --height 720 \
  --fps 30

# 使用 ArUco 检测器
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py --detector aruco

# 带串口输出
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --serial /dev/ttyUSB0 --baud 115200
```

### 浏览器访问

启动后在浏览器打开：

```
http://<Q6A-IP>:8080/
```

页面左侧为实时视频画面，右侧为控制面板。

### 面板功能

**实时信息显示**：
- 摄像头设备、分辨率、FOURCC、输入 FPS
- VISION_TARGET（cx, cy, err_x, err_y, confidence, status）
- 性能指标（capture_fps, detect_ms, loop_ms）
- 串口状态

**HSV 网页调参**（color 检测器时显示）：
- 拖动 h_min / h_max / s_min / s_max / v_min / v_max / min_area 滑条
- 修改后 300ms 内自动生效，无需重启
- 点击 **Reset** 按钮恢复默认红色目标参数

**操作按钮**：
- **Save Snapshot**：保存当前帧到 `logs/web_snapshots/`
- **Save Mask**：保存当前 HSV mask 到 `logs/web_snapshots/`
- **Start Record**：开始录制数据集到 `dataset/record_<timestamp>/`
- **Stop Record**：停止录制
- **Download Last**：下载最近一张截图

**日志查看器**：
- 自动刷新最近日志
- 点击 Refresh 手动刷新

### API 接口

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/status` | GET | 返回完整状态 JSON |
| `/api/target` | GET | 返回 VISION_TARGET JSON |
| `/api/config` | GET | 返回当前检测器配置 |
| `/api/config` | POST | 更新检测器配置（HSV / 类型） |
| `/api/snapshot` | POST | 保存截图 |
| `/api/start_record` | POST | 开始录制 |
| `/api/stop_record` | POST | 停止录制 |
| `/api/logs` | GET | 返回最近日志 |

**API 示例**：

```bash
# 获取当前状态
curl http://localhost:8080/api/status

# 获取目标信息
curl http://localhost:8080/api/target

# 修改 HSV 参数
curl -X POST http://localhost:8080/api/config \
  -H "Content-Type: application/json" \
  -d '{"h_min":0, "h_max":15, "s_min":100}'

# 重置 HSV
curl -X POST http://localhost:8080/api/config \
  -H "Content-Type: application/json" \
  -d '{"reset":true}'

# 切换检测器
curl -X POST http://localhost:8080/api/config \
  -H "Content-Type: application/json" \
  -d '{"type":"aruco"}'

# 保存截图
curl -X POST http://localhost:8080/api/snapshot
```

### 数据采集流程

1. 浏览器打开面板，确认视频画面正常
2. 将目标放在摄像头前
3. 调整 HSV 参数直到目标被正确识别（status=OK）
4. 点击 **Start Record** 开始录制
5. 移动目标采集不同角度/距离的样本
6. 点击 **Stop Record** 停止
7. 数据保存在 `~/q6a_vision_setup/dataset/record_<timestamp>/`

---

### 低延迟 Web 预览

Web Debug Panel 采用多线程架构，Web 预览不会阻塞检测和串口输出：

- **capture_thread**：只读摄像头帧，保持 30FPS
- **detect_thread**：独立运行检测，更新目标
- **serial_thread**：独立串口输出
- **MJPEG generator**：按 preview_fps 限帧，降分辨率+降 JPEG 质量

```bash
# 低延迟模式（推荐）
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --host 0.0.0.0 \
  --port 8080 \
  --detector color \
  --fourcc MJPG \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --low-latency
```

`--low-latency` 等效于：
- `--preview-width 640` `--preview-height 360`
- `--preview-fps 15`
- `--jpeg-quality 65`

**效果**：
- 摄像头仍 1280x720@30
- 检测线程尽量 30Hz
- Web 预览 640x360@15FPS
- 浏览器断开不影响检测和串口

**自定义预览参数**：

```bash
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --preview-width 480 \
  --preview-height 270 \
  --preview-fps 10 \
  --jpeg-quality 50 \
  --detect-fps 30 \
  --capture-buffer-size 1
```

| 参数 | 默认 | 说明 |
|------|------|------|
| `--preview-width` | 640 | 预览流宽度 |
| `--preview-height` | 360 | 预览流高度 |
| `--preview-fps` | 15 | 预览流帧率上限 |
| `--jpeg-quality` | 70 | JPEG 压缩质量 (1-100) |
| `--detect-fps` | 30 | 检测线程目标 FPS |
| `--capture-buffer-size` | 1 | 摄像头缓冲区 (1=最低延迟) |
| `--low-latency` | - | 一键低延迟预设 |

### 性能测试

```bash
# 先启动 web_debug_panel.py，然后运行：
bash ~/q6a_vision_setup/scripts/benchmark_web_panel.sh 8080

# 输出保存到
cat ~/q6a_vision_setup/logs/web_panel_benchmark.txt
```

---

## 20c. YOLO 人体检测 Web 调试

### 适用场景

- 不需要 ArUco / AprilTag 实物标记
- 可直接对人做检测
- 适合云台追人功能验证
- 通过 Web 界面实时调试检测参数

### 模型准备

```bash
# 检查/下载 YOLO 模型
bash ~/q6a_vision_setup/scripts/check_yolo_model.sh

# 模型位置
ls ~/q6a_vision_setup/models/yolov8n.pt
```

第一次运行需要下载 yolov8n.pt（约 6MB）。无网络时需手动放置模型文件。

### 启动命令

```bash
source ~/q6a_vision_setup/scripts/activate_env.sh

# 人体检测模式
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --host 0.0.0.0 \
  --port 8080 \
  --detector yolo_person \
  --fourcc MJPG \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --low-latency \
  --yolo-imgsz 320 \
  --yolo-conf 0.35 \
  --yolo-detect-fps 5

# 通用 YOLO 检测（所有 COCO 类别）
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --detector yolo \
  --port 8080

# HOG 人体检测（兜底方案，不推荐）
python3 ~/q6a_vision_setup/vision_app/web_debug_panel.py \
  --detector hog_person \
  --port 8080
```

浏览器打开：`http://<Q6A-IP>:8080/`

### 参数说明

| 参数 | 默认 | 说明 |
|------|------|------|
| `--yolo-model` | `~/q6a_vision_setup/models/yolov8n.pt` | YOLO 模型路径 |
| `--yolo-imgsz` | 320 | 推理图像尺寸（越小越快，精度越低） |
| `--yolo-conf` | 0.35 | 置信度阈值 |
| `--yolo-iou` | 0.45 | NMS IoU 阈值 |
| `--yolo-max-det` | 10 | 最大检测数 |
| `--yolo-detect-fps` | 5 | YOLO 检测目标 FPS |
| `--target-select` | largest | 目标选择方式（largest / center） |
| `--no-download-model` | - | 禁止自动下载模型 |

### Web 页面功能

当 detector=yolo_person 时，Web 页面显示：

- **YOLO 面板**：模型名、imgsz、置信度、推理耗时、检测数量
- **视频叠加**：所有人体 bbox（细框）+ 选中目标（粗框 + class_name + confidence）
- **目标丢失**：画面显示 "TARGET LOST"
- **HSV 滑条**：自动隐藏（YOLO 不使用 HSV）
- **YOLO 滑条**：conf 和 imgsz 可运行时调整

### API 接口

```bash
# 获取状态（含 YOLO 信息）
curl http://localhost:8080/api/status

# 修改 YOLO 参数（不重载模型）
curl -X POST http://localhost:8080/api/yolo_config \
  -H "Content-Type: application/json" \
  -d '{"conf": 0.5, "imgsz": 480}'
```

### 性能预期

> **注意**：Q6A CPU 上的 YOLO 推理仅用于功能验证，不保证实时性。

- imgsz=320：约 150-300ms/帧，约 3-7 FPS
- imgsz=480：约 300-500ms/帧，约 2-3 FPS
- imgsz=640：约 500-1000ms/帧，约 1-2 FPS

建议使用 `--yolo-detect-fps 5`，检测结果在帧间复用，Web 预览仍然流畅。

最终实时方案应转 QAI/QNN/NPU 或更轻量模型。

### 性能测试

```bash
# 先启动 yolo_person Web Debug Panel，然后运行：
bash ~/q6a_vision_setup/scripts/benchmark_yolo_person.sh 8080

# 输出保存到
cat ~/q6a_vision_setup/logs/yolo_person_benchmark.txt
```

### 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 第一次启动很慢 | 需要下载 yolov8n.pt | 提前运行 check_yolo_model.sh |
| 检测不到人 | 人太远/太小/光照差 | 降低 yolo-conf，增大 yolo-imgsz |
| 检测不稳定 | 帧间目标跳动 | 使用 target-select=center |
| 模型加载失败 | ultralytics 未安装 | pip install ultralytics |
| 无网络环境 | 无法下载模型 | 手动放置 yolov8n.pt 到 models/ |

### 和云台闭环的关系

- Web 面板只做调试显示
- VISION_TARGET（cx, cy, err_x, err_y）可通过串口发给 STM32
- 云台装好后可直接追 selected person target
- 串口协议不变：`$VT,seq,cx,cy,err_x,err_y,conf,status,checksum`

---

## 21. 一键视觉环境检查

```bash
bash ~/q6a_vision_setup/scripts/run_vision_env_checks.sh
```

**检查项目**：
1. Python 包版本
2. OpenCV 版本和功能
3. ONNX Runtime 可用性
4. 摄像头连通性
5. ArUco 生成/检测
6. AprilTag 可用性
7. GStreamer 版本
8. YOLOv8 可用性

**输出日志**：`~/q6a_vision_setup/logs/vision_env_checks.txt`

---

## 21b. Q6A NPU / QAIRT / QAI AppBuilder 官方验证流程

### 当前阶段目标

按照 Radxa Dragon Q6A 官方 NPU 教程，逐步验证：

1. 板端 NPU / FastRPC 诊断
2. 官方 ResNet50 QAIRT 快速验证
3. 安装完整 QAIRT SDK
4. QAI AppBuilder 安装
5. 官方 QAI AppBuilder demo 验证
6. 最后评估接入 Web Debug Panel

> **重要**：先验证官方示例，再考虑 YOLO NPU 集成。不跳步。

### 官方 SoC 参数

| 参数 | 值 |
|------|-----|
| SoC | QCS6490 |
| PRODUCT_SOC | 6490 |
| DSP_ARCH | 68 (Hexagon v68) |
| QAIRT_VERSION | 2.42.0.251225 |

### FastRPC 检查清单

| 检查项 | 路径 |
|--------|------|
| ADSP 设备 | `/dev/fastrpc-adsp` |
| CDSP 设备 | `/dev/fastrpc-cdsp` |
| CDSP Secure | `/dev/fastrpc-cdsp-secure` |
| DSP 库目录 | `/usr/lib/dsp` |

### QAIRT SDK 安装

```bash
# 1. 安装 QAIRT SDK（下载+解压）
bash ~/q6a_vision_setup/scripts/q6a_install_qairt_sdk.sh
# 输出: logs/qairt_sdk_install.txt

# 2. 加载 QAIRT 环境变量
source ~/q6a_vision_setup/scripts/q6a_qairt_env.sh
# 设置: QAIRT_SDK_ROOT, QNN_SDK_ROOT, ADSP_LIBRARY_PATH 等

# 3. 检查 SDK 依赖
bash ~/q6a_vision_setup/scripts/q6a_check_qairt_sdk.sh
# 输出: logs/qairt_sdk_check.txt
```

**安装路径**：
- 下载目录：`~/q6a_vision_setup/npu/downloads/`
- 解压目录：`~/q6a_vision_setup/npu/qairt/`
- SDK 根目录：`~/q6a_vision_setup/npu/qairt/qairt/2.42.0.251225`

### 完整验证流程

按顺序执行：

```bash
# 1. 深度 NPU 诊断
bash ~/q6a_vision_setup/scripts/q6a_npu_diag.sh
# 输出: logs/q6a_npu_diag.txt

# 2. ResNet50 QAIRT 快速验证（验证 NPU 可用）
bash ~/q6a_vision_setup/scripts/q6a_resnet50_qairt_test.sh
# 输出: logs/resnet50_qairt_test.txt

# 3. 安装 QAIRT SDK
bash ~/q6a_vision_setup/scripts/q6a_install_qairt_sdk.sh
# 输出: logs/qairt_sdk_install.txt

# 4. 检查 SDK 依赖
bash ~/q6a_vision_setup/scripts/q6a_check_qairt_sdk.sh
# 输出: logs/qairt_sdk_check.txt

# 5. 安装 QAI AppBuilder
bash ~/q6a_vision_setup/scripts/q6a_install_qai_appbuilder.sh
# 输出: logs/qai_appbuilder_install.txt

# 6. 准备 QAI demo（修复 qai_libs 链接）
bash ~/q6a_vision_setup/scripts/q6a_prepare_qai_demo_with_qairt.sh
# 输出: logs/qai_demo_prepare_with_qairt.txt

# 7. 运行 QAI AppBuilder demo
bash ~/q6a_vision_setup/scripts/q6a_run_qai_demos_with_qairt.sh
# 输出: logs/qai_demos_with_qairt.txt

# 8. 检查 YOLOv8 NPU 结果
bash ~/q6a_vision_setup/scripts/q6a_check_yolov8_npu_result.sh
# 输出: logs/yolov8_npu_result_summary.txt

# 9. NPU 状态汇总
bash ~/q6a_vision_setup/scripts/q6a_npu_summary.sh
# 输出: logs/q6a_npu_summary.txt
```

### NPU 工作目录

```
~/q6a_vision_setup/npu/
├── logs/                     # NPU 测试日志
├── models/                   # NPU 模型文件
├── downloads/                # QAIRT SDK 下载目录
├── qairt/                    # QAIRT SDK 解压目录
│   └── qairt/2.42.0.251225/ # SDK 根目录
└── ai-engine-direct-helper/  # QAI AppBuilder 仓库
```

### 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| SDK 下载失败 | Qualcomm Software Center 需要登录 | 手动下载 zip 放入 `npu/downloads/` |
| QNN_SDK_ROOT 未设置 | 未加载 QAIRT 环境 | `source q6a_qairt_env.sh` |
| libQnnHtp.so 找不到 | SDK 解压路径不对 | 检查 `qairt/qairt/2.42.0.251225/lib/` |
| Python 版本不匹配 | 官方建议 3.10，当前 3.12 | 先验证能否运行，不能再单独建 3.10 环境 |
| QAI demo 失败 | qai_libs 链接不对 | 运行 `q6a_prepare_qai_demo_with_qairt.sh` |
| yolov8_det 失败 | QNN/Hexagon 库路径问题 | 检查 ADSP_LIBRARY_PATH 和 LD_LIBRARY_PATH |

### 验收标准

全部 PASS 后才能进入 YOLO NPU 集成：

- [ ] `/dev/fastrpc-cdsp` 存在
- [ ] `/usr/lib/dsp` 存在
- [ ] ResNet50 QAIRT 示例通过
- [ ] QAIRT SDK 安装成功
- [ ] libQnnHtp.so 存在
- [ ] hexagon-v68/unsigned 存在
- [ ] qai_appbuilder import 成功
- [ ] QAI AppBuilder demo 运行成功
- [ ] yolov8_det demo 运行成功

---

## 21c. QAI AppBuilder 2.38 独立环境

### 为什么需要独立环境

PyPI 的 `qai_appbuilder` 2.40.0 与 Radxa 官方 `radxa-dev` 分支的示例代码 API 不匹配，导致：

- `TypeError: Inference(): incompatible function arguments`
- `DspTransport.openSession qnn_open failed, 0x80000406`

Radxa 官方文档指定使用 `qai_appbuilder-2.38.0-cp312-cp312-linux_aarch64.whl`，因此创建独立 venv，不污染 Web Debug Panel 的主 venv。

### 独立环境路径

```
~/q6a_vision_setup/npu/venv_qai238/    # 独立 Python 3.12 venv
```

### 调试顺序

```bash
# 1. 创建独立 venv + 安装 qai_appbuilder 2.38.0
bash ~/q6a_vision_setup/scripts/q6a_create_qai238_env.sh
# 输出: logs/qai238_env_create.txt

# 2. 加载环境变量
source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh

# 3. 准备 samples 和 qai_libs 链接
bash ~/q6a_vision_setup/scripts/q6a_prepare_qai238_samples.sh
# 输出: logs/qai238_prepare_samples.txt

# 4. 最小 import 测试
bash ~/q6a_vision_setup/scripts/q6a_qai238_minimal_test.sh
# 输出: logs/qai238_minimal_test.txt

# 5. 运行轻量 demo
bash ~/q6a_vision_setup/scripts/q6a_run_qai238_light_demo.sh
# 输出: logs/qai238_light_demo.txt

# 6. 运行 yolov8_det demo
bash ~/q6a_vision_setup/scripts/q6a_run_qai238_yolov8_det.sh
# 输出: logs/qai238_yolov8_det.txt

# 7. 如果 DSP 仍失败，跑 ADSP path A/B/C 对比
bash ~/q6a_vision_setup/scripts/q6a_qai238_adsp_path_ab_test.sh
# 输出: logs/qai238_adsp_path_ab_test.txt

# 8. 如果 TypeError 仍出现，检查 API 差异
bash ~/q6a_vision_setup/scripts/q6a_qai238_api_inspect.sh
# 输出: logs/qai238_api_inspect.txt

# 9. NPU 状态汇总（含 QAI 2.38 检查）
bash ~/q6a_vision_setup/scripts/q6a_npu_summary.sh
# 输出: logs/q6a_npu_summary.txt
```

### 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| Wheel 下载 403 | GitHub releases 限制 | 从 Radxa 官方文档获取备用链接 |
| DSP transport 0x80000406 | ADSP_LIBRARY_PATH 不对 | 跑 `q6a_qai238_adsp_path_ab_test.sh` 找最佳路径 |
| TypeError: Inference() | qai_appbuilder 版本不匹配 | 确认用 2.38.0，不是 2.40.0 |
| qai_libs 链接断 | SDK lib 目录不对 | 跑 `q6a_prepare_qai238_samples.sh` |

---

## 21d. Web Debug Panel NPU YOLO

### 前置条件

- QAIRT SDK 2.42.0.251225 已安装
- qai_appbuilder 2.38.0 已安装（venv_qai238）
- yolov8_det NPU demo 已通过（infer_ms ~13.45ms）

### 启动

```bash
# 一键启动（自动激活 venv + 加载环境）
bash ~/q6a_vision_setup/scripts/start_web_npu.sh

# 自定义参数
bash ~/q6a_vision_setup/scripts/start_web_npu.sh --port 8082 --all-classes --conf 0.3
```

浏览器打开：`http://<Q6A-IP>:8082/`

### 和 CPU YOLO 对比

| 指标 | CPU YOLOv8n | NPU yolov8_det |
|------|-------------|----------------|
| 推理耗时 | ~208ms | ~13.45ms |
| FPS | ~5 | ~70+ |
| 加速比 | - | **~15.5x** |
| venv | 主 venv | venv_qai238 |

### 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--port` | 8082 | Web 端口 |
| `--person-only` | True | 只检测人体 |
| `--all-classes` | - | 检测所有 COCO 类别 |
| `--conf` | 0.45 | NMS 置信度阈值 |
| `--iou` | 0.7 | NMS IoU 阈值 |
| `--target-select` | largest | 目标选择方式 |
| `--low-latency` | - | 低延迟预览模式 |
| `--serial` | - | 串口输出 |
| `--send-rate` | 30 | 串口发送频率 |

### Web 页面显示

- **NPU YOLO** 标签（橙色）
- infer_ms / npu_fps / capture_fps / stream_fps
- 所有检测框（细框）+ 选中目标（粗框）
- TARGET person + confidence
- TARGET LOST 状态
- 串口状态

### API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/status` | GET | 完整状态 |
| `/api/target` | GET | 目标信息 |
| `/api/config` | POST | 运行时修改 conf/iou |
| `/api/snapshot` | POST | 保存截图 |
| `/api/logs` | GET | 日志 |
| `/stream` | GET | MJPEG 视频流 |

### 性能测试

```bash
# 先启动 NPU Web 面板，然后运行：
bash ~/q6a_vision_setup/scripts/benchmark_web_npu.sh 8082
# 输出: logs/web_npu_benchmark.txt
```

### 注意

- NPU Web 面板运行在独立 venv_qai238，不要用主 venv 跑
- 现阶段先单独调试，稳定后再考虑合并进主 Web Debug Panel
- 模型文件在 `npu/ai-engine-direct-helper/samples/linux/python/yolov8_det/models/yolov8_det.bin`

---

## 22. 当前阶段建议

### 云台未装配前的工作重点

- [x] MJPG 1280x720@30 摄像头输入
- [x] 摄像头自动识别
- [x] OpenCV 基础检测（ColorBlobDetector）
- [x] ArUco / AprilTag 检测
- [x] ONNX Runtime CPU 环境
- [x] YOLOv8 CPU 验证环境（yolo_person 检测已跑通）
- [x] 串口目标输出（带 checksum）
- [x] 性能统计（FPS/detect_ms/loop_ms）
- [x] 相机标定工具
- [x] 数据采集工具
- [x] GStreamer / Web 预览
- [ ] NPU / QAIRT 官方验证（进行中）
- [ ] QAI AppBuilder 安装和验证
- [ ] YOLO NPU 集成

### 工作优先级建议

1. **视觉检测调试**：使用 ColorBlobDetector 调试 HSV 阈值
2. **相机标定**：采集标定图片，获取内参和畸变系数
3. **数据采集**：为目标检测模型准备训练数据
4. **远程预览**：通过 Web 界面远程调试摄像头
5. **ArUco/AprilTag**：用于相机位姿估计测试

### 后续阶段（云台装配后）

- [ ] UART/CAN 到 STM32 闭环控制
- [ ] NPU / QAI AppBuilder 推理
- [ ] YOLOv8 模型集成（NPU加速）
- [ ] 云台 PID 参数调试
- [ ] 目标跟踪算法（KCF、SORT）

---

## 23. USB3.0 高速全局快门摄像头适配

### 摄像头参数

| 项目 | 值 |
|------|-----|
| 型号 | USB3.0 S02-V1 |
| 接口 | USB3.0 |
| 供电 | 5V |
| 传感器尺寸 | 1/2" |
| 快门 | Global Shutter |
| 像素尺寸 | 4.8 × 4.8 μm² |
| 动态范围 | 77dB |
| 镜头 | 3.5mm |
| 视场角 | 85° D / 68° H / 46° V |

### 标称帧率说明

**重要**: 720P 最高 **不是** 400FPS。

| 分辨率 | MJPEG | YUV |
|--------|-------|-----|
| 1280×1024 | 200fps | 100fps |
| 1280×720 | 200fps | 100fps |
| 960×540 | 200fps | 200fps |
| 848×480 | 200fps | 200fps |
| 640×512 | 400fps | 400fps |
| 640×480 | 400fps | 400fps |

400FPS 仅在 640×480 或 640×512 级别可用。

### 三项测试

1. **极致采样 + WebView**: 纯 V4L2/OpenCV 帧率测试，WebView 低帧率预览不影响采集
2. **NPU YOLO + 新摄像头 + WebView**: NPU 推理 + 高速采集 + 低帧率预览
3. **2025 E 题视觉复刻 + WebView**: 黑框+红靶+激光点检测，仅视觉不接云台

### 启动命令

```bash
# 1. 摄像头模式枚举
bash ~/q6a_vision_setup/scripts/list_highspeed_camera_modes.sh

# 2. V4L2 纯采样 benchmark
bash ~/q6a_vision_setup/scripts/benchmark_highspeed_v4l2.sh /dev/video2 1280 720 MJPG 200
bash ~/q6a_vision_setup/scripts/benchmark_highspeed_v4l2.sh /dev/video2 640 480 MJPG 400

# 3. OpenCV 采样 benchmark
source ~/q6a_vision_setup/scripts/activate_env.sh
python3 ~/q6a_vision_setup/tests/highspeed_opencv_benchmark.py --device /dev/video2 --width 1280 --height 720 --fps 200 --fourcc MJPG

# 4. 高速摄像头 WebView
python3 ~/q6a_vision_setup/vision_app/web_highspeed_view.py --device /dev/video2 --width 640 --height 480 --fourcc MJPG --fps 400 --port 8090

# 5. NPU YOLO + 高速摄像头
bash ~/q6a_vision_setup/scripts/start_web_npu_highspeed.sh

# 6. E2025 视觉
bash ~/q6a_vision_setup/scripts/start_web_e2025.sh

# 7. 一键验收
bash ~/q6a_vision_setup/scripts/run_new_camera_adaptation_checks.sh
```

### 性能指标解释

| 指标 | 说明 |
|------|------|
| `capture_fps` | 摄像头实际采集帧率（capture_thread 读取速度） |
| `read_fps` | OpenCV benchmark 实测帧率（含 Python 开销） |
| `npu_fps` | NPU YOLO 推理帧率（受模型推理速度限制） |
| `detect_fps` | E2025 检测帧率（传统视觉，通常高于 NPU） |
| `frame_age_ms` | 当前处理帧的年龄（从采集到处理的延迟） |
| `skipped_frames` | NPU 处理期间被跳过的采集帧数 |

### 注意事项

- **WebView 不参与极速采样评估**。WebView 是低帧率预览，不影响 capture_thread。
- **V4L2 benchmark** (`benchmark_highspeed_v4l2.sh`) 是最接近真实采集上限的测试，无 Python/OpenCV 开销。
- **OpenCV benchmark** (`highspeed_opencv_benchmark.py`) 代表实际 Python 程序能拿到的帧率。
- **NPU YOLO 不会因为相机 400FPS 就变 400FPS**。NPU 推理约 12ms/帧，上限约 70-80 FPS。
- **2025 E 题主线应优先传统视觉**（HSV + 轮廓），速度远快于 NPU YOLO。

### 新增文件列表

```
~/q6a_vision_setup/
├── vision_app/
│   ├── highspeed_camera.py            # 高速摄像头工具模块
│   ├── web_highspeed_view.py          # 高速摄像头 WebView
│   ├── web_npu_highspeed_camera.py    # NPU YOLO + 高速摄像头面板
│   ├── e2025_detector.py              # E2025 视觉检测器
│   └── web_e2025_vision.py            # E2025 WebView
├── scripts/
│   ├── list_highspeed_camera_modes.sh # 摄像头模式枚举
│   ├── benchmark_highspeed_v4l2.sh    # V4L2 纯采样 benchmark
│   ├── start_web_npu_highspeed.sh     # NPU 高速面板启动脚本
│   ├── benchmark_npu_highspeed_camera.sh # NPU 高速 benchmark
│   ├── start_web_e2025.sh             # E2025 WebView 启动脚本
│   └── run_new_camera_adaptation_checks.sh # 一键验收
├── tests/
│   └── highspeed_opencv_benchmark.py  # OpenCV 采样 benchmark
└── tools/
    └── e2025_replay.py                # E2025 离线测试工具
```

---

## 23b. USB3 摄像头清晰度优先调试

### 为什么高速模式会糊

1. **曝光过长**: 高帧率下每帧曝光时间极短，传感器被迫用高增益补偿，噪声大
2. **增益过高**: 模拟/数字增益拉高亮度的同时放大噪声
3. **镜头没对焦**: 手动镜头需要物理旋转调焦，出厂默认不一定合焦
4. **MJPEG 压缩**: MJPG 有损压缩，低码率下细节丢失严重
5. **Web 预览降分辨率**: 预览缩放会隐藏实际清晰度

### 推荐测试顺序

```bash
# 1. 查看摄像头支持哪些控制项
bash ~/q6a_vision_setup/scripts/camera_controls_dump.sh /dev/video2

# 2. 多模式清晰度对比
source ~/q6a_vision_setup/scripts/activate_env.sh
python3 ~/q6a_vision_setup/tests/camera_clarity_benchmark.py --device /dev/video2 --save-samples

# 3. 调焦辅助（实时清晰度分数）
python3 ~/q6a_vision_setup/vision_app/web_focus_assist.py --device /dev/video2 --port 8093

# 4. 曝光/增益扫描
python3 ~/q6a_vision_setup/tools/exposure_gain_sweep.py --device /dev/video2 --save

# 5. 清晰模式 WebView
python3 ~/q6a_vision_setup/vision_app/web_highspeed_view.py --device /dev/video2 --clarity-mode --draw-sharpness --port 8090
```

### 推荐清晰模式

| 模式 | 说明 |
|------|------|
| 1280×720 MJPG 30fps | 最稳定，清晰度最高 |
| 1280×720 MJPG 60fps | 平衡帧率和清晰度 |
| 1280×1024 MJPG 30fps | 更高分辨率，适合远距离 |
| 1280×720 YUYV 30fps | 无压缩，最清晰，带宽大 |
| 1280×720 YUYV 60fps | 无压缩高速，需 USB3.0 |

如果 YUYV 稳定可用，优先选 YUYV（无 MJPG 压缩损失）。

### 清晰度评分

使用 Laplacian 方差衡量清晰度：

```python
score = cv2.Laplacian(gray, cv2.CV_64F).var()
```

- **> 200**: 非常清晰
- **100~200**: 清晰
- **30~100**: 一般
- **< 30**: 模糊

### 注意事项

- **当前目标是清晰度优先**，不追求 400FPS 极限帧率。
- **后续换黑白镜头/黑白模组**后再恢复高速测试。
- Focus Assist 页面 (`web_focus_assist.py`) 用于手动调焦，显示实时清晰度分数。
- 曝光增益扫描脚本会自动尝试发现摄像头支持的控制项名称。

### 清晰度调试新增文件

```
scripts/camera_controls_dump.sh      # V4L2 控制项枚举
tests/camera_clarity_benchmark.py    # 多模式清晰度对比
tools/exposure_gain_sweep.py         # 曝光/增益扫描
vision_app/web_focus_assist.py       # 调焦辅助 WebView (port 8093)
vision_app/web_highspeed_view.py     # 新增 --clarity-mode --draw-sharpness
```

---

## 23c. 摄像头双 Profile 使用策略

### 概述

根据实测，1280×720 MJPG 60fps 清晰模式实际采集约 35FPS，高速模式帧率更高但画面略糊。
因此将摄像头使用拆分为两个 profile：

| Profile | 分辨率 | 编码 | 目标FPS | 实际FPS | 优先级 | 用途 |
|---------|--------|------|---------|---------|--------|------|
| `yolo_clear` | 1280×720 | MJPG | 60 | ~35 | 清晰度 | NPU YOLO / 人体检测 |
| `e2025_fast` | 640×480 | MJPG | 200 | ~100 | 低延迟 | E题传统视觉 |

### 为什么这样分

- **YOLO 依赖清晰语义特征**：分辨率越高、画面越清晰，NPU 检测效果越好。帧率够用即可（NPU 推理约 12ms/帧，上限 ~80FPS）。
- **E 题依赖阈值/轮廓/靶心/激光点**：传统视觉对分辨率要求不高，但对帧间延迟敏感。低分辨率高帧率更合适。
- **E 题仍需验证 OK 率和误差抖动**，不能只看 FPS。

### 快速启动

```bash
# YOLO 清晰模式（NPU venv）
bash ~/q6a_vision_setup/scripts/start_yolo_clear_npu.sh

# E2025 高速模式（主 venv）
bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh

# 覆盖摄像头设备
Q6A_CAMERA_DEVICE=/dev/video0 bash ~/q6a_vision_setup/scripts/start_yolo_clear_npu.sh
Q6A_CAMERA_DEVICE=/dev/video0 bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh
```

### 配置文件

Profile 配置存储在 `config/camera_profiles.yaml`，可通过 Python 工具加载：

```bash
python3 ~/q6a_vision_setup/vision_app/camera_profiles.py yolo_clear
python3 ~/q6a_vision_setup/vision_app/camera_profiles.py e2025_fast
python3 ~/q6a_vision_setup/vision_app/camera_profiles.py --list
```

支持环境变量覆盖：`Q6A_CAMERA_DEVICE`, `Q6A_CAMERA_WIDTH`, `Q6A_CAMERA_HEIGHT`, `Q6A_CAMERA_FOURCC`, `Q6A_CAMERA_FPS`。

### Benchmark

```bash
bash ~/q6a_vision_setup/scripts/benchmark_camera_profiles.sh /dev/video2
```

分别测试两个 profile 的 OpenCV read_fps、Laplacian 清晰度、亮度，以及运行中面板的 capture_fps / npu_fps / detect_fps。

输出：
- `logs/camera_profiles_benchmark.txt` — 文本报告
- `logs/camera_profiles_benchmark.csv` — 结构化数据

### E2025 稳定性指标

E2025 Web 面板新增以下指标：

| 指标 | 说明 |
|------|------|
| `target_ok_rate` | 红靶检出率 |
| `laser_ok_rate` | 激光点检出率 |
| `frame_ok_rate` | 完整帧（靶+激光均找到）比率 |
| `err_rms_px` | 误差 RMS（像素） |
| `err_jitter_px` | 误差抖动（连续帧差分 RMS） |
| `detect_ms_avg` | 平均检测耗时 |

### 双 Profile 新增文件

```
config/camera_profiles.yaml              # 摄像头 profile 配置
vision_app/camera_profiles.py            # profile 加载工具
scripts/start_yolo_clear_npu.sh          # YOLO 清晰模式启动脚本
scripts/start_e2025_fast.sh              # E2025 高速模式启动脚本
scripts/benchmark_camera_profiles.sh     # 双 profile benchmark
```

### 修改文件

```
vision_app/web_debug_panel_npu.py        # 新增 --profile-name, profile 显示
vision_app/web_e2025_vision.py           # 新增 --profile-name, 稳定性指标
vision_app/web_highspeed_view.py         # 新增 --profile-name
```

---

## 23d. E2025 靶纸视觉复刻

### 靶纸结构

2025 电赛 E 题靶纸结构：
- 白色 A4 纸背景
- **粗黑色矩形边框** — 最稳定的定位参考
- **红色细线同心圆** — 不是实心红色块，是细线圆环
- **红色中心小点** — 实心红色小圆
- **蓝紫色激光点** — 运行时出现

### 为什么不能用普通 red blob

红色同心圆是**细线**，不是实心块。如果只找最大红色轮廓，会把断裂的圆环细线当成多个小 blob，无法正确找到圆心。必须使用椭圆拟合 + 圆心聚合。

### 检测流程

```
1. 预处理 → GaussianBlur + HSV + Gray
2. 黑框检测 → gray < threshold → 形态学 → 面积/比例筛选 → ROI
3. 红色同心圆 → HSV 双区间 mask → dilate+close → fitEllipse → 圆心 median
   兜底: HoughCircles → mask moments
4. 中心红点 → connected components → 小面积高圆度 → 靠近参考中心
5. 激光点 → HSV 蓝紫 + 高亮斑点(S>20) → 排除红/黑 → 亮度评分
6. target_center = 0.7*rings_center + 0.3*dot_center (两者都有时)
7. err = laser - target
```

### 快速测试

```bash
# 生成合成靶纸
python3 ~/q6a_vision_setup/tools/generate_e2025_target.py \
  --with-laser --laser-x 540 --laser-y 730 \
  --out ~/q6a_vision_setup/test_images/e2025_target_synth.png

# 静态图测试
python3 ~/q6a_vision_setup/tests/e2025_static_image_test.py \
  --image ~/q6a_vision_setup/test_images/e2025_target_synth.png

# 回归测试 (7 个 case)
bash ~/q6a_vision_setup/scripts/run_e2025_static_regression.sh

# Web 面板
bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh
```

### 合成靶纸参数

```bash
python3 tools/generate_e2025_target.py \
  --width 1024 --height 1400 \
  --rings 5 --ring-step 55 \
  --with-laser --laser-x 540 --laser-y 730 \
  --blur 0 --brightness 1.0 --noise 0 --perspective 0.0
```

支持扰动：`--blur N`（模糊）、`--brightness 0.7`（变暗）、`--noise 15`（噪声）、`--perspective 0.05`（透视）。

### 回归测试 cases

| Case | 描述 | 期望 |
|------|------|------|
| case_01 | 标准+激光 | OK |
| case_02 | 无激光 | NO_LASER |
| case_03 | 模糊+激光 | OK |
| case_04 | 透视+激光 | OK (误差允许稍大) |
| case_05 | 变暗+激光 | OK |
| case_06 | 激光偏左上 | OK |
| case_07 | 激光偏右下 | OK |

### 分阶段耗时统计

每帧检测输出 `timing` 字段：

| 阶段 | 说明 |
|------|------|
| `preprocess_ms` | GaussianBlur + HSV + Gray |
| `black_frame_ms` | 黑框检测 |
| `red_rings_ms` | 红色同心圆 + 中心红点 |
| `center_dot_ms` | 中心红点 (通常很快) |
| `laser_dot_ms` | 激光点检测 |
| `total_ms` | 总耗时 |

可通过 timing 判断瓶颈在哪一步。

### fast_mode

`--fast-mode` 或 `E2025Detector(fast_mode=True)` 启用高速模式：
- 黑框每 10 帧检测一次，中间帧复用缓存
- 红色同心圆每 5 帧检测一次，中间帧复用缓存
- 激光点每帧检测
- 输出 `black_frame_reused` / `target_center_reused` 标记

适用场景：靶纸静止，只需高频跟踪激光点。

### Freeze Target Center

Web 面板提供 Freeze/Unfreeze 按钮：
- **Freeze**: 冻结当前靶心坐标，后续只检测激光点
- **Unfreeze**: 恢复正常检测
- 适合单独测试激光点检测速度和稳定性

### 真实摄像头调试流程

```bash
# 1. 采集真实样张
python3 ~/q6a_vision_setup/tools/capture_e2025_samples.py \
  --device /dev/video2 --count 20 --interval 0.5

# 2. 批量离线测试
python3 ~/q6a_vision_setup/tools/e2025_batch_test.py \
  --input-dir ~/q6a_vision_setup/dataset/e2025_real/

# 3. Web 面板实时调参
bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh

# 4. 实时性能测试 (需先启动 Web 面板)
bash ~/q6a_vision_setup/scripts/benchmark_e2025_realtime.sh
```

### E2025 新增文件

```
tools/generate_e2025_target.py           # 合成靶纸生成
tests/e2025_static_image_test.py         # 静态图测试
scripts/run_e2025_static_regression.sh   # 回归测试 (7 cases)
tools/capture_e2025_samples.py           # 真实摄像头采样
tools/e2025_batch_test.py                # 真实图片批量测试
scripts/benchmark_e2025_realtime.sh      # 实时性能测试
```

---

## 23e. E2025 Target-Only 模式

### 为什么需要 Target-Only 模式

在调试靶纸识别时，激光点检测会带来干扰：
- 激光点误检导致误差箭头乱飞
- 状态文字和误差信息太多，干扰调试
- 无法专注调优靶纸边框和同心圆的检测参数

Target-Only 模式只做三件事：
1. **检测靶纸黑色边框** — 使用白色纸面检测，避免把黑色背景误认为边框
2. **检测红色同心圆** — 使用 HoughCircles + 红色 HSV 双路线
3. **标出圆心** — 十字标记

### 检测流程 (v3)

```
1. 白色纸面检测 → HSV (V>120, S<80) → 面积/比例筛选 → 排除接近整图的区域
2. 边框定位 → 白色区域的外接矩形 → corners
3. 同心圆检测 (双路线):
   A. HoughCircles (灰度 + CLAHE) → 多圆聚类取圆心
   B. 红色 HSV mask → fitEllipse → 圆心 median
   兜底: 中心红点作为圆心
4. 中心红点 → connected components → 小面积高圆度
5. target_center = 0.7*rings_center + 0.3*dot_center
```

### 快速启动

```bash
# 激活环境
source ~/q6a_vision_setup/scripts/activate_env.sh

# 启动 Target-Only Web 面板 (默认模式)
bash ~/q6a_vision_setup/scripts/start_e2025_fast.sh

# 浏览器打开
# http://<Q6A-IP>:8092/
```

### 启动参数

```bash
# Target-Only 模式 (默认)
python3 ~/q6a_vision_setup/vision_app/web_e2025_vision.py --target-only

# Full E2025 模式 (含激光点)
python3 ~/q6a_vision_setup/vision_app/web_e2025_vision.py --full-e2025
```

### Web 面板显示 (Target-Only)

- **视频叠加**: 绿色边框线 + 红色同心圆 + 黄色圆心十字
- **状态文字**: Status / method / detect_ms (左上角小字)
- **侧栏信息**:
  - Frame found / method / center
  - Rings found / method / count / center
  - Center dot found / center
  - Target center
  - Stability metrics
- **Mask 预览**: white_mask / red_mask / black_mask

### 静态图片测试

```bash
# 先通过 Web 面板 "Save Raw" 按钮保存一张真实图片
# 然后运行测试
python3 ~/q6a_vision_setup/tests/e2025_target_only_image_test.py \
  --image ~/q6a_vision_setup/test_images/e2025_real_debug.jpg

# 输出目录
ls ~/q6a_vision_setup/logs/e2025_target_only_test/
# overlay.jpg - 检测结果叠加图
# red_mask.jpg - 红色 mask
# white_mask.jpg - 白色纸面 mask
# result.json - 检测结果
```

### 边框检测改进

旧版问题：把整个黑色背景或整张图误认为边框。

新版改进：
1. **优先检测白色纸面**: HSV (V>120, S<80) 找白色区域
2. **排除整图候选**: 宽度 > 0.92W 且高度 > 0.92H 的区域被拒绝
3. **排除边缘贴合**: x<3 且 y<3 且 w>0.9W 的区域被拒绝
4. **白色内部矩形**: 画的是白色区域的边界，不是黑色外框

### 同心圆检测改进

旧版问题：红色细线很淡时，纯 HSV blob 方式不稳定。

新版改进：
1. **双路线检测**:
   - 路线 A: HoughCircles (灰度 + CLAHE 增强) → 适合大多数场景
   - 路线 B: 红色 HSV mask + fitEllipse → 红色明显时使用
2. **降低 red_s_min**: 默认 30 (旧版 50)，适应淡红色细线
3. **ROI 限制**: 只在靶纸内部搜索，减少误检
4. **圆心聚类**: 多个圆的圆心取 median，剔除离群点

### status 状态

| 状态 | 含义 |
|------|------|
| `OK` | 边框和圆心都找到 |
| `NO_RINGS` | 边框找到，但同心圆/圆心没找到 |
| `LOST` | 边框也没找到 |

### Target-Only 新增/修改文件

```
vision_app/e2025_detector.py              # v3: target_only 参数 + 新检测逻辑
vision_app/web_e2025_vision.py            # v3: 默认 target-only + 简化界面
tests/e2025_target_only_image_test.py     # 新增: 静态图片测试
scripts/start_e2025_fast.sh               # 更新: 默认 target-only 模式
```

### 参数调优建议

| 参数 | 默认 | 说明 |
|------|------|------|
| `--white-v-min` | 120 | 白色纸面 V 最小值，降低可检测更暗的纸 |
| `--white-s-max` | 80 | 白色纸面 S 最大值，升高可检测偏色的纸 |
| `--red-s-min` | 30 | 红色 S 最小值，降低可检测更淡的红线 |
| `--red-v-min` | 50 | 红色 V 最小值 |
| `--black-threshold` | 80 | 黑色灰度阈值 |

---

## 24. 新增文件列表（历史）

```
~/q6a_vision_setup/
├── vision_app/
│   ├── camera_utils.py          # 摄像头工具函数
│   ├── aruco_test.py            # ArUco 检测脚本
│   ├── apriltag_test.py         # AprilTag 检测脚本
│   ├── yolo_cpu_test.py         # YOLOv8 CPU 测试
│   └── web_preview.py           # MJPEG Web 预览
├── tools/
│   ├── generate_aruco.py        # ArUco 生成工具
│   ├── capture_calib_images.py  # 标定图片采集
│   ├── calibrate_camera.py      # 相机标定脚本
│   └── capture_dataset.py       # 数据集采集工具
├── tests/
│   └── onnxruntime_check.py     # ONNX Runtime 检查
├── scripts/
│   ├── gst_camera_test.sh       # GStreamer 测试
│   └── run_vision_env_checks.sh # 一键环境检查
├── calib_images/                # 标定图片目录
└── dataset/raw/                 # 数据集目录
```

---

## 25. 当前未完成事项

- [ ] CAN 设备树配置（需确认 Q6A GPIO CAN 引脚映射）
- [ ] 外接 CAN 收发器硬件连接
- [ ] fastrpc-test 安装验证
- [ ] QNN SDK v68 安装
- [ ] QAI AppBuilder Python 包安装
- [ ] NPU 加速推理集成
- [ ] STM32 CAN 协议定义和实现
- [ ] 云台 PID 参数调试
- [ ] 目标跟踪算法（如 KCF、SORT）

---

## 26. 黄色色块识别 YellowBlockDetector

### 适用场景

- 简单黄色色块追踪（云台目标跟踪验证）
- 摄像头 + WebView + 目标中心输出链路验证
- HSV 参数在线调参验证
- 后续可直接对接云台追踪控制

### 启动命令

```bash
bash ~/q6a_vision_setup/scripts/start_yellow_block.sh
```

### 浏览器访问

```
http://<Q6A-IP>:8094/
```

### HSV 默认参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| h_min | 18 | 黄色色相下限 |
| h_max | 45 | 黄色色相上限 |
| s_min | 60 | 饱和度下限 |
| v_min | 80 | 明度下限 |
| min_area | 100 | 最小轮廓面积 |
| max_area | 999999 | 最大轮廓面积 |
| morph_kernel | 5 | 形态学核大小 |
| target_select | largest | 目标选择：largest / center |

### 输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| status | str | OK / LOST |
| cx / cy | float | 目标中心坐标 |
| err_x / err_y | float | 相对画面中心的偏差 |
| bbox | [x1,y1,x2,y2] | 目标边界框 |
| area | float | 轮廓面积 |
| confidence | float | 置信度 0.0~1.0 |
| detect_ms | float | 检测耗时(ms) |
| mask_area | int | mask 白色像素面积 |

### Web 面板功能

- 实时视频流（overlay 模式）
- 黄色 mask 预览（mask 模式，页面可切换）
- HSV 参数滑条实时调参
- 目标 bbox / 中心点 / 画面中心十字绘制
- err_x / err_y / area / confidence / detect_ms 实时显示
- Snapshot 保存功能

### 静态测试

```bash
# 生成合成测试图
python3 ~/q6a_vision_setup/tools/generate_yellow_block_test.py \
    --out ~/q6a_vision_setup/test_images/yellow_block_synth.png

# 运行静态检测
python3 ~/q6a_vision_setup/tests/yellow_block_static_test.py \
    --image ~/q6a_vision_setup/test_images/yellow_block_synth.png \
    --out-dir ~/q6a_vision_setup/logs/yellow_block_static_test/
```

### 回归测试

```bash
bash ~/q6a_vision_setup/scripts/run_yellow_block_regression.sh
```

回归测试自动生成 7 组合成图（暗背景、亮背景、小色块、大色块、模糊、噪声、偏中心），
逐个检测并输出 `logs/yellow_block_regression/summary.csv`。

判定标准：
- status 必须为 OK
- center error < 10 px

### API 接口

| 路由 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 面板页面 |
| `/stream` | GET | MJPEG 视频流（overlay） |
| `/mask` | GET | MJPEG 视频流（mask） |
| `/api/status` | GET | 完整状态 JSON |
| `/api/target` | GET | 目标状态 JSON |
| `/api/config` | GET/POST | 获取/设置 HSV 参数 |
| `/api/snapshot` | POST | 保存截图 |
| `/api/logs` | GET | 日志缓冲区 |

### 文件列表

```
vision_app/detectors.py               # YellowBlockDetector + draw_yellow_overlay
vision_app/web_yellow_block.py        # Web 面板 (Flask, 端口 8094)
scripts/start_yellow_block.sh         # 启动脚本
tests/yellow_block_static_test.py     # 静态图测试
tools/generate_yellow_block_test.py   # 合成测试图生成
scripts/run_yellow_block_regression.sh # 回归测试
```

---

## 27. 通用上下位机串口通信协议 comm

### 概述

通用二进制串口通信协议，用于 Q6A / Jetson 与 STM32 下位机通信。

- 纯 Python 实现，无 ROS / Docker 依赖
- 仅依赖 pyserial
- 支持 Linux / Jetson / Q6A 全平台
- 协议设计便于 STM32 C 端实现

### 硬件

- Q6A UART6 接蓝牙串口模块
- 默认波特率 115200
- 后续可移植 Jetson（不写死设备路径）

### 帧格式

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
9+N       2      CRC16      uint16 LE
```

总帧长 = 11 + N

### CRC-16/CCITT-FALSE

```
多项式 poly   = 0x1021
初始值 init   = 0xFFFF
异或值 xorout = 0x0000
输入反转      = False
输出反转      = False

计算范围：VERSION 到 PAYLOAD 末尾（不含 SOF 和 CRC）

测试向量：crc16_ccitt_false(b"123456789") == 0x29B1
```

### 消息类型

| ID    | 名称              | 说明 |
|-------|-------------------|------|
| 0x01  | HEARTBEAT         | uptime_ms(u32) + status(u8) |
| 0x02  | PING              | timestamp_ms(u32) |
| 0x03  | PONG              | timestamp_ms(u32) |
| 0x10  | VISION_TARGET     | 视觉目标（22 bytes） |
| 0x11  | VISION_TARGET_EXT | 扩展视觉目标（48 bytes） |
| 0x20  | GIMBAL_CMD        | 云台指令（预留） |
| 0x21  | GIMBAL_STATUS     | 云台状态（预留） |
| 0x30  | PARAM_SET         | 参数设置（预留） |
| 0x31  | PARAM_ACK         | 参数应答（预留） |
| 0x40  | DEBUG_TEXT        | UTF-8 调试文本 |
| 0x41  | DEBUG_FLOATS      | timestamp_ms(u32) + count(u8) + float32[count] |

### VISION_TARGET 格式 (22 bytes)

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

### 使用方法

#### 扫描串口

```bash
python3 ~/q6a_vision_setup/scripts/list_serial_ports.py
```

#### 发送测试包

```bash
python3 ~/q6a_vision_setup/tools/send_comm_demo.py \
    --port /dev/ttyUSB0 --baud 115200 --mode vision_sine --rate 20
```

模式：heartbeat / ping / vision_sine / debug_text / debug_floats

#### 接收测试包

```bash
python3 ~/q6a_vision_setup/tools/recv_comm_demo.py \
    --port /dev/ttyS6 --baud 115200 --hex --csv
```

#### Python 代码调用

```python
from comm.serial_link import SerialLink

# 发送
with SerialLink("/dev/ttyUSB0", 115200) as link:
    link.send_vision_target(1, 0, 320.0, 240.0, 10.0, -5.0, 0.95)

# 接收
with SerialLink("/dev/ttyS6", 115200) as link:
    for pkt in link.read_packets():
        print(f"msg=0x{pkt.msg_id:02X} seq={pkt.seq}")
```

### STM32 C 端移植注意事项

1. **字节序**：所有多字节数值统一 little-endian
2. **CRC16**：CRC-16/CCITT-FALSE（poly=0x1021, init=0xFFFF），可用查表法加速
3. **状态机**：逐字节查找帧头 0xAA 0x55，收到后按偏移读取 LEN
4. **半包/粘包**：维护接收缓冲区，累积到 LEN+11 字节再解析
5. **超时**：帧头后超过 100ms 未收完整帧则丢弃重同步
6. **最大 payload**：建议 256 bytes
7. **序列号**：0~65535 循环，用于检测丢帧

### 常见串口设备名

| 设备名 | 说明 |
|--------|------|
| /dev/ttyUSB0 | USB 转串口（CH340/CP2102/FTDI） |
| /dev/ttyACM0 | USB CDC ACM（Arduino 等） |
| /dev/ttyS* | 板载 UART（Q6A UART6 = /dev/ttyS6） |
| /dev/ttyTHS* | Jetson UART |
| /dev/ttyHS* | 高速 UART |

### 文件列表

```
comm/
├── __init__.py          # 模块入口，导出所有公共 API
├── crc16.py             # CRC-16/CCITT-FALSE 实现
├── protocol.py          # 帧编码/解码/StreamParser
├── messages.py          # 消息类型定义和 pack/unpack
├── serial_link.py       # 串口通信高层封装
└── README.md            # 详细协议文档

scripts/list_serial_ports.py     # 串口设备扫描
tools/send_comm_demo.py          # 发送演示程序
tools/recv_comm_demo.py          # 接收演示程序
tests/test_comm_protocol.py      # 单元测试（40+ 用例）
```
