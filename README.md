# Q6A 高速视觉框架使用手册

本项目是 Jetson 新版视觉框架在 **Radxa Dragon Q6A** 上的对应部署版。目标是让 Q6A 和 Jetson 拥有尽量一致的使用体验：相同的项目结构、相同的 Web UI、相同的运行参数、相同的录制/回放/延迟统计接口；硬件相关部分则保留 Q6A 自己的高速相机路径和 QNN/NPU YOLO 推理。

项目目录：

```bash
cd ~/q6a_vision_setup
```

Q6A 地址：

```text
http://192.168.137.54
```

## 1. 核心结论

### 1.1 使用体验与 Jetson 对齐

Q6A 版已经同步 Jetson 新版框架的这些能力：

```text
1. 新版 Web 调试面板：视频预览、状态卡片、日志、截图、参数区。
2. MJPEG 懒编码：没有浏览器连接时不做 JPEG 编码，减少 CPU 占用。
3. 高速 YOLO Runtime：采集、推理、预览、统计线程解耦。
4. 录制 / 回放：可以保存真实相机帧，也可以离线复现实验。
5. 延迟统计：支持 CSV 记录推理和端到端延迟数据。
6. 黄色色块、电赛 E 题、YOLO 人物/通用目标检测入口统一。
7. 相机参数自动匹配：根据 v4l2-ctl 输出自动选择摄像头真实支持的帧率。
```

### 1.2 Q6A 与 Jetson 的差异

Q6A 不使用 TensorRT，也没有 Jetson 的 `nvv4l2decoder`。本项目按平台保留以下差异：

| 项目 | Jetson | Q6A |
|---|---|---|
| YOLO 推理 | TensorRT / CUDA | QNN / HTP NPU |
| 默认 YOLO 入口 | `apps/yolo_person/app.py` / `apps/yolo_trt/app.py` | `apps/yolo_npu/app.py` |
| MJPG 解码 | `nvv4l2decoder` 硬件解码 | 当前系统默认 `jpegdec`，如后续有硬件 JPEG 插件可接入 |
| 相机后端 | `gstreamer` | `auto`，优先 GStreamer，失败回退 V4L2 |
| 默认项目路径 | `~/jetson_vision_setup` | `~/q6a_vision_setup` |

### 1.3 摄像头默认走高速路径

Q6A 相机模块会读取：

```bash
v4l2-ctl -d /dev/videoX --list-formats-ext
```

然后把请求帧率映射到设备真实支持的模式。例如：

```text
请求 640x480 MJPG 350fps -> 如果摄像头真实支持 400fps，则 GStreamer caps 使用 400/1
请求 1280x720 MJPG 180fps -> 如果摄像头真实支持 200fps，则 GStreamer caps 使用 200/1
```

这样避免 OpenCV/GStreamer 使用一个摄像头不接受的近似帧率导致打开慢、卡住或实际降帧。

## 2. 环境准备

进入项目：

```bash
cd ~/q6a_vision_setup
```

普通视觉 App 使用项目虚拟环境：

```bash
source ~/q6a_vision_setup/venv/bin/activate
```

如果使用 NPU YOLO，需要先进入 QAI/QNN 环境：

```bash
source ~/q6a_vision_setup/npu/venv_qai238/bin/activate
source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh
```

检查 OpenCV 是否支持 GStreamer：

```bash
python3 - <<'PY'
import cv2
print("cv2:", cv2.__version__, cv2.__file__)
print("GStreamer:", "YES" if "GStreamer:                   YES" in cv2.getBuildInformation() else "NO")
PY
```

检查摄像头：

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video2 --list-formats-ext
```

高帧率裸流测试：

```bash
v4l2-ctl -d /dev/video2 \
  --set-fmt-video=width=640,height=480,pixelformat=MJPG \
  --set-parm=400 \
  --stream-mmap \
  --stream-count=1000 \
  --stream-to=/dev/null
```

## 3. 快速运行

### 3.1 YOLO NPU 人物识别

```bash
cd ~/q6a_vision_setup
source venv/bin/activate
source npu/venv_qai238/bin/activate
source scripts/q6a_qai238_env.sh

python3 apps/yolo_npu/app.py \
  --device /dev/video2 \
  --width 1280 --height 720 \
  --fps 180 \
  --camera-backend auto \
  --person-only
```

浏览器打开：

```text
http://192.168.137.54:8096
```

如果你用的是 640x480 高速模式：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --camera-backend auto \
  --person-only
```

说明：如果摄像头真实支持 400fps，程序会自动把 GStreamer caps 对齐到 400fps。

### 3.2 YOLO NPU 通用目标识别

去掉 `--person-only` 即可输出 COCO 80 类目标：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video2 \
  --width 1280 --height 720 \
  --fps 180 \
  --camera-backend auto \
  --conf 0.45 \
  --iou 0.70
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--person-only` | 只保留 COCO class 0，也就是 person |
| `--conf 0.45` | 置信度阈值 |
| `--iou 0.70` | NMS IoU 阈值 |
| `--target-select largest` | 选择面积最大的目标 |
| `--target-select center` | 选择离画面中心最近的目标 |
| `--detect-rate 30` | 限制 NPU 推理频率，0 表示每个新帧都尝试推理 |
| `--web-fps 15` | Web MJPEG 输出帧率 |
| `--stream-scale 0.75` | Web 预览缩放，降低编码压力 |

### 3.3 黄色色块识别

```bash
source ~/q6a_vision_setup/venv/bin/activate
python3 apps/yellow_block/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --camera-backend auto
```

浏览器：

```text
http://192.168.137.54:8094
```

常用参数：

```bash
python3 apps/yellow_block/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --h-min 22 --h-max 40 \
  --s-min 80 --v-min 100 \
  --min-area 100 \
  --target-select largest
```

### 3.4 电赛 E 题靶纸检测

```bash
source ~/q6a_vision_setup/venv/bin/activate
python3 apps/e2025_target/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --camera-backend auto \
  --fast-mode
```

浏览器：

```text
http://192.168.137.54:8095
```

默认只做靶纸目标检测。如果还要检测激光点：

```bash
python3 apps/e2025_target/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --camera-backend auto \
  --fast-mode \
  --with-laser
```

## 4. Web UI

新版 Web UI 与 Jetson 侧保持同款布局，接口如下：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 调试面板 |
| `GET` | `/stream` | MJPEG 视频流 |
| `GET` | `/video_feed` | 兼容旧路径的视频流 |
| `GET` | `/api/status` | 状态 JSON |
| `GET` | `/api/logs` | 最近 200 条日志 |
| `GET/POST` | `/api/snapshot` | 保存当前画面截图 |
| `GET/POST` | `/api/config` | 获取或修改运行参数，取决于 App 是否接入 ConfigManager |

状态 JSON 的主要字段：

```text
camera.device          摄像头节点
camera.resolution      分辨率
camera.actual_fps      打开后的目标帧率
camera.backend         实际后端
target.cx/cy           目标中心
target.err_x/err_y     相对画面中心误差
target.confidence      置信度
target.status          OK / LOST / INIT / CAMERA_ERROR
perf.capture_fps       摄像头采集线程帧率
perf.detect_fps        检测线程帧率
perf.infer_ms          推理耗时
perf.stream_fps        Web 输出帧率
perf.jpeg_ms           JPEG 编码耗时
perf.frames_skipped    推理线程跳过的旧帧数
preview.client_count   当前浏览器连接数
```

## 5. 录制与回放

录制真实相机数据：

```bash
python3 apps/yellow_block/app.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --camera-backend auto \
  --record logs/record_yellow_001
```

YOLO 录制：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video2 \
  --width 1280 --height 720 \
  --fps 180 \
  --camera-backend auto \
  --person-only \
  --record logs/record_yolo_001
```

回放：

```bash
python3 apps/yellow_block/app.py \
  --replay logs/record_yellow_001 \
  --no-web
```

说明：

```text
录制会保存 JPEG 帧和 JSONL 元数据。
回放模式不需要摄像头，适合离线复现检测结果和调参。
```

## 6. 性能测试

摄像头清晰度和帧率扫描：

```bash
python3 tests/camera_clarity_benchmark.py \
  --device /dev/video2 \
  --duration 3 \
  --min-fps 120 \
  --save-samples
```

V4L2 裸流测试：

```bash
python3 tests/v4l2_stream_benchmark.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fourcc MJPG \
  --fps 350
```

OpenCV/GStreamer 高速测试：

```bash
python3 tests/highspeed_opencv_benchmark.py \
  --device /dev/video2 \
  --width 640 --height 480 \
  --fps 350 \
  --backend auto
```

YOLO 单帧测试：

```bash
source npu/venv_qai238/bin/activate
source scripts/q6a_qai238_env.sh
python3 tests/yolo_npu_single_frame_test.py
```

## 7. 推荐运行参数

### 7.1 彩色高速相机

```bash
--device /dev/video2 --width 640 --height 480 --fps 350 --camera-backend auto
```

或：

```bash
--device /dev/video2 --width 1280 --height 720 --fps 180 --camera-backend auto
```

### 7.2 黑白高速相机

先查看格式：

```bash
v4l2-ctl -d /dev/videoX --list-formats-ext
```

如果输出支持 `GREY` / `YUYV`，优先测试裸流帧率：

```bash
v4l2-ctl -d /dev/videoX \
  --set-fmt-video=width=640,height=480,pixelformat=GREY \
  --set-parm=350 \
  --stream-mmap \
  --stream-count=1000 \
  --stream-to=/dev/null
```

当前通用 App 默认 BGR 输入，黑白相机如需极限性能，可继续把检测器改为直接吃单通道灰度图，减少格式转换。

## 8. 故障排查

### 8.1 打不开摄像头

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video2 --list-formats-ext
```

确认设备节点后显式指定：

```bash
python3 apps/yellow_block/app.py --device /dev/video2
```

### 8.2 GStreamer 打开慢或卡住

尝试强制 V4L2：

```bash
python3 apps/yellow_block/app.py \
  --device /dev/video2 \
  --camera-backend v4l2
```

如果 V4L2 可以、GStreamer 不行，优先检查 OpenCV 是否启用 GStreamer：

```bash
python3 - <<'PY'
import cv2
print(cv2.getBuildInformation())
PY
```

### 8.3 YOLO NPU 初始化失败

确认已经 source 环境：

```bash
source ~/q6a_vision_setup/npu/venv_qai238/bin/activate
source ~/q6a_vision_setup/scripts/q6a_qai238_env.sh
echo $QNN_SDK_ROOT
```

确认默认模型存在：

```bash
ls -lh ~/q6a_vision_setup/npu/ai-engine-direct-helper/samples/linux/python/yolov8_det/models/yolov8_det.bin
```

### 8.4 Web 有画面但 detect_fps 低

先降低 Web 开销：

```bash
--web-fps 10 --stream-scale 0.5 --web-quality 60
```

再限制推理频率：

```bash
--detect-rate 30
```

### 8.5 没浏览器时仍然占用高

新版 MJPEG 默认没有客户端不编码。如果需要强制生成 overlay 才加：

```bash
--always-overlay
```

平时不要开这个参数。

## 9. 串口通信协议

Q6A 上位机与 `knexus_driver_module` 下位机当前使用同一套轻量二进制帧：

```text
SOF(0xA5 0x5A)
LEN(uint16 little-endian)
PAYLOAD
CRC16(uint16 little-endian, CRC-16/CCITT-FALSE over LEN + PAYLOAD)
EOF(0x0D 0x0A)
```

黄色色块默认 payload：

```text
长度: 13 bytes
格式: <Bfff
字段:
  msg_id      uint8   固定 0x10
  err_x       float32 little-endian
  err_y       float32 little-endian
  confidence  float32 little-endian
```

这与下位机 `knx_vision.c` 的要求一致：

```text
KNX_VISION_MSG_ID      = 0x10
KNX_VISION_PAYLOAD_LEN = 13
payload[1:5]           = err_x
payload[5:9]           = err_y
payload[9:13]          = confidence
```

串口参数与 STM32 USART2 对齐：

```text
921600 baud, 8 data bits, no parity, 1 stop bit, no flow control
```

推荐启动：

```bash
python3 apps/yellow_block/app.py \
  --width 640 --height 480 \
  --fps 400 \
  --serial-port /dev/ttyHS1 \
  --baud 921600
```

如果怀疑没有发送，加调试参数：

```bash
python3 apps/yellow_block/app.py \
  --width 640 --height 480 \
  --fps 400 \
  --serial-port /dev/ttyHS1 \
  --baud 921600 \
  --serial-debug \
  --serial-rate 50
```

说明：

```text
1. 默认只有检测 OK 时才发送。
2. --serial-debug 会打印每一帧发送的 hex。
3. --serial-send-lost 可以在 LOST 时也发送。
4. --serial-format framed 是下位机需要的 A5 5A 帧壳，默认就是 framed。
5. --serial-format raw 只用于示波器/串口工具调试，不适合当前 knexus 下位机。
```

## 10. 项目结构

```text
apps/
  yolo_npu/             Q6A QNN/NPU YOLO
  yellow_block/         黄色色块识别
  e2025_target/         电赛 E 题靶纸检测

vision_framework/
  camera/               Q6A 相机打开、V4L2 模式解析、GStreamer pipeline
  detection/            通用 DetectorBase、黄色色块、E2025
  runtime/              通用 App 运行封装
  yolo/                 高速 YOLO runtime
  web/                  新版 Web dashboard 和 MJPEG stream
  record/               录制与回放
  tracking/             SORT 轻量跟踪
  utils/                绘图、FPS、延迟统计

vision_app/
  npu_yolo_detector.py  Q6A 原生 QNN/NPU YOLO 检测器

tests/
  camera_clarity_benchmark.py
  highspeed_opencv_benchmark.py
  v4l2_stream_benchmark.py
  yolo_npu_single_frame_test.py
```

## 11. 最小验收命令

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

python3 -m py_compile \
  vision_framework/web/dashboard.py \
  vision_framework/web/mjpeg.py \
  vision_framework/camera/camera_utils.py \
  vision_framework/runtime/detector_app.py \
  vision_framework/yolo/highspeed.py \
  apps/yellow_block/app.py \
  apps/e2025_target/app.py \
  apps/yolo_npu/app.py
```

黄色色块：

```bash
python3 apps/yellow_block/app.py --device /dev/video2 --width 640 --height 480 --fps 350
```

E2025：

```bash
python3 apps/e2025_target/app.py --device /dev/video2 --width 640 --height 480 --fps 350 --fast-mode
```

YOLO NPU：

```bash
source npu/venv_qai238/bin/activate
source scripts/q6a_qai238_env.sh
python3 apps/yolo_npu/app.py --device /dev/video2 --width 1280 --height 720 --fps 180 --person-only
```
