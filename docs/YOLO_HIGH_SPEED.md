# 高速 YOLO 通用框架手册

本文档只讲 YOLO 相关内容。项目总览见 `README.md`。

## 1. 设计目标

普通 OpenCV 写法通常是：

```text
read frame -> infer -> draw -> imencode -> next frame
```

这会让摄像头采集被推理、画框和 Web 编码拖慢。高速 YOLO 框架改成：

```text
capture thread  ->  只保存最新帧
detect thread   ->  按 detect-rate 处理最新帧
web thread      ->  按 web-fps 编码最新 overlay
```

结果：

```text
1. 摄像头持续高速排空 buffer
2. 推理永远拿最新帧，不排队处理旧帧
3. Web 连接不会直接阻塞采集和推理
4. 新 YOLO 后端只需要实现 detect(frame_bgr)
```

## 2. 文件结构

```text
vision_framework/yolo/
  __init__.py
  highspeed.py          # 通用高速 YOLO Runtime
  model_convert.py      # YOLO 模型转换命令生成接口

vision_app/
  npu_yolo_detector.py  # QAI/QAIRT NPU YOLO detector

apps/yolo_npu/
  app.py                # 现有 NPU YOLO app

scripts/
  yolo_model_convert.py # 模型转换计划 CLI
```

## 3. 快速运行

加载环境：

```bash
cd ~/q6a_vision_setup
source venv/bin/activate
source scripts/q6a_qai238_env.sh
```

自动选择摄像头：

```bash
python3 apps/yolo_npu/app.py --person-only
```

指定摄像头：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --width 1280 --height 720 \
  --fps 180 \
  --backend auto \
  --person-only
```

打开 Web：

```text
http://<Q6A_IP>:8096
```

当前节点不确定时先查：

```bash
v4l2-ctl --list-devices
bash scripts/list_cameras.sh
```

## 4. 命令行参数

### 4.1 摄像头参数

```text
--device          摄像头节点；不填则自动选择
--width           请求宽度
--height          请求高度
--fps             请求 FPS，框架会贴合摄像头真实档位
--fourcc          默认 MJPG
--backend         auto/gstreamer/v4l2
```

示例：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --width 640 --height 480 \
  --fps 350 \
  --fourcc MJPG \
  --backend auto \
  --person-only
```

### 4.2 推理参数

```text
--person-only       只保留 person 类
--model-path        指定 QNN .bin 模型
--imgsz             模型输入尺寸
--conf              置信度阈值
--iou               NMS IoU 阈值
--target-select     largest/center，主目标选择策略
--detect-rate       最大推理频率，<=0 表示每个新帧都尝试推理
```

示例：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --conf 0.35 \
  --iou 0.6 \
  --target-select center \
  --detect-rate 40
```

### 4.3 Web 参数

```text
--web-port        Web 端口，默认 8096
--web-fps         MJPEG 输出帧率
--stream-scale    Web 预览缩放
--overlay-rate    overlay 绘制限频，<=0 跟随 detect-rate
--jpeg-quality    JPEG 质量，10..95
--no-web          不启动 Web
--always-overlay  无浏览器连接时也生成 overlay
```

示例：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --web-fps 10 \
  --stream-scale 0.5 \
  --overlay-rate 10 \
  --jpeg-quality 50
```

### 4.4 串口参数

```text
--port /dev/ttyMSM0
--baud 921600
```

示例：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --port /dev/ttyMSM0 \
  --baud 921600
```

默认 payload：

```python
struct.pack("<Bfff", 0x10, cx, cy, confidence)
```

## 5. 推荐运行模式

### 5.1 性能基准模式

不启动 Web，减少 JPEG 编码干扰：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --no-web \
  --detect-rate 30
```

看控制台输出：

```text
[STATS] cap=160 det=29.9 stream=0.0 infer=11.5ms enc=0.0ms status=OK n=1
```

### 5.2 调试观察模式

保留较流畅 Web：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --web-fps 25 \
  --stream-scale 0.75 \
  --jpeg-quality 60
```

### 5.3 控制闭环模式

推理频率稳定，Web 只低频监控：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --detect-rate 40 \
  --web-fps 5 \
  --stream-scale 0.5 \
  --jpeg-quality 45 \
  --port /dev/ttyMSM0 \
  --baud 921600
```

### 5.4 低分辨率高速采样

降低解码和 resize 压力：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --width 640 --height 480 \
  --fps 350 \
  --person-only \
  --detect-rate 30
```

## 6. Runtime API

最直接的用法：

```python
from vision_framework.yolo import HighSpeedYoloRuntime

runtime = HighSpeedYoloRuntime(
    lambda: MyYoloDetector(),
    device="/dev/video0",
    width=1280,
    height=720,
    fps=180,
    backend="auto",
    detect_rate=30,
    web_port=8096,
    web_fps=15,
    stream_scale=0.75,
)
runtime.run()
```

使用配置对象：

```python
from vision_framework.yolo import HighSpeedYoloConfig, HighSpeedYoloRuntime

config = HighSpeedYoloConfig(
    device="/dev/video0",
    width=1280,
    height=720,
    fps=180,
    backend="auto",
    detect_rate=30,
    web_fps=10,
    stream_scale=0.5,
    title="My YOLO",
)

runtime = HighSpeedYoloRuntime(lambda: MyYoloDetector(), config=config)
runtime.run()
```

复用 argparse：

```python
import argparse
from vision_framework.yolo import (
    HighSpeedYoloRuntime,
    add_highspeed_yolo_args,
    runtime_config_from_args,
)

parser = argparse.ArgumentParser()
add_highspeed_yolo_args(parser, default_web_port=8097, default_title="My YOLO")
parser.add_argument("--my-model", required=True)
args = parser.parse_args()

runtime = HighSpeedYoloRuntime(
    lambda: MyYoloDetector(args.my_model),
    config=runtime_config_from_args(args, title="My YOLO"),
)
runtime.run()
```

## 7. Detector 合约

框架会调用：

```python
result = detector.detect(frame_bgr)
```

推荐返回：

```python
{
    "status": "OK",
    "cx": 640.0,
    "cy": 360.0,
    "err_x": 0.0,
    "err_y": 0.0,
    "confidence": 0.86,
    "class_id": 0,
    "class_name": "person",
    "bbox": [500, 120, 780, 700],
    "detections": [
        {
            "cx": 640.0,
            "cy": 360.0,
            "bbox": [500, 120, 780, 700],
            "confidence": 0.86,
            "class_id": 0,
            "class_name": "person"
        }
    ],
    "infer_ms": 11.5,
    "npu": True
}
```

最少返回：

```python
{
    "status": "LOST",
    "cx": frame_bgr.shape[1] / 2,
    "cy": frame_bgr.shape[0] / 2,
    "confidence": 0.0,
    "detections": [],
    "infer_ms": 0.0
}
```

完整最小 detector：

```python
class MyYoloDetector:
    name = "my_yolo"
    error = None

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        return {
            "status": "LOST",
            "cx": w / 2.0,
            "cy": h / 2.0,
            "confidence": 0.0,
            "detections": [],
            "infer_ms": 0.0,
        }

    def close(self):
        pass
```

## 8. 现有 NPU Detector

文件：

```text
vision_app/npu_yolo_detector.py
```

已经做的优化：

```text
1. OpenCV resize + cvtColor + NumPy float32 预处理
2. NumPy NMS
3. 修复 QAI Inference 入参
4. QNN profiling 尽量关闭
5. PerfProfile BURST 在模型生命周期内设置
```

NPU 只负责模型推理，以下仍在 CPU：

```text
MJPG 解码
BGR -> RGB
resize
float32 归一化
YOLO decode/NMS
Web overlay/JPEG
```

## 9. 模型转换接口

生成转换计划：

```bash
python3 scripts/yolo_model_convert.py \
  --source models/person.pt \
  --output-dir models/export/person_416 \
  --imgsz 416 \
  --input-name images \
  --input-layout NHWC \
  --quant fp16
```

输出 JSON：

```bash
python3 scripts/yolo_model_convert.py \
  --source models/person.pt \
  --output-dir models/export/person_416 \
  --imgsz 416 \
  --json
```

直接用 Python 接口：

```python
from vision_framework.yolo import YoloModelConvertSpec, build_conversion_plan

spec = YoloModelConvertSpec(
    source="models/person.pt",
    output_dir="models/export/person_416",
    imgsz=416,
    input_name="images",
    input_layout="NHWC",
    quant="fp16",
)
plan = build_conversion_plan(spec)
for step in plan["steps"]:
    print(step)
```

注意：

```text
1. Ultralytics 导出 ONNX 可以在 Q6A 或 PC 上做
2. QNN/HTP 转换强依赖 QAIRT SDK 版本和主机平台
3. 转换前必须确认模型 input name、input layout、输出节点
4. 当前项目的脚本默认只生成命令计划，不直接执行完整转换链
```

参考 Qualcomm 工具文档：

```text
npu/ai-engine-direct-helper/tools/convert/onnx2bin/README.md
```

## 10. Web/API

接口：

```text
GET /             Web UI
GET /stream       MJPEG stream
GET /api/status   状态 JSON
GET /api/logs     运行日志
```

`/api/status` 字段：

```text
camera             当前摄像头和模式
capture_fps        采集 FPS
detect_fps         推理循环 FPS
stream_fps         Web 输出 FPS
infer_ms           detector 推理耗时
encode_ms          JPEG 编码耗时
frame_age_ms       推理开始时帧年龄
frames_skipped     推理线程跳过的旧帧数
detect_total       累计推理次数
status             OK/LOST/CAMERA_ERROR
target_x/y         主目标中心
confidence         主目标置信度
class_name         主目标类别
detections         当前检测数量
model_error        detector 错误信息
client_count       当前 Web stream 连接数
```

命令行查看：

```bash
curl http://127.0.0.1:8096/api/status
curl http://127.0.0.1:8096/api/logs
```

## 11. 性能判断

### 11.1 capture_fps 低

先测试摄像头链路：

```bash
python3 tests/highspeed_opencv_benchmark.py \
  --device /dev/video0 \
  --width 1280 --height 720 \
  --fps 180 \
  --backend auto \
  --read-mode raw
```

如果裸 V4L2 高、OpenCV 低，瓶颈通常是 MJPG 解码。

### 11.2 detect_fps 低

看 `infer_ms`：

```text
detect_fps 上限大约 = 1000 / infer_ms
```

如果 `infer_ms=11.5ms`，理论上单线程推理上限约 87fps，但还要加预处理、后处理、调度和 Web 开销。当前 25-30fps 是合理区间。

优化顺序：

```text
1. 降低 Web：--web-fps 5 --stream-scale 0.5
2. 降低模型输入：--imgsz 416 或 320，配套转换模型
3. 训练 person-only 单类模型
4. C++/NPU 下沉 YOLO decode/NMS
```

### 11.3 Web 打开后性能下降

降低预览负载：

```bash
python3 apps/yolo_npu/app.py \
  --device /dev/video0 \
  --person-only \
  --web-fps 8 \
  --stream-scale 0.5 \
  --overlay-rate 8 \
  --jpeg-quality 45
```

### 11.4 摄像头节点错误

如果日志里出现 Qualcomm Venus decoder 或不是 capture device：

```bash
v4l2-ctl --list-devices
```

改用 USB Camera 对应节点，或者省略 `--device`。

## 12. 新增一个 YOLO App 示例

创建 `apps/my_yolo/app.py`：

```python
#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from vision_framework.yolo import (
    HighSpeedYoloRuntime,
    add_highspeed_yolo_args,
    runtime_config_from_args,
)


class MyYoloDetector:
    name = "my_yolo"
    error = None

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        return {
            "status": "LOST",
            "cx": w / 2.0,
            "cy": h / 2.0,
            "confidence": 0.0,
            "detections": [],
            "infer_ms": 0.0,
        }


def main():
    parser = argparse.ArgumentParser()
    add_highspeed_yolo_args(parser, default_web_port=8097, default_title="My YOLO")
    args = parser.parse_args()

    runtime = HighSpeedYoloRuntime(
        lambda: MyYoloDetector(),
        config=runtime_config_from_args(args, title="My YOLO"),
    )
    runtime.run()


if __name__ == "__main__":
    main()
```

运行：

```bash
python3 apps/my_yolo/app.py --device /dev/video0 --backend auto
```

## 13. 当前建议

如果目标是继续提升 YOLO：

```text
第一优先级：person-only 小模型，416/320 输入
第二优先级：将 decode/NMS 从 Python 下沉
第三优先级：Web 只做低频监控，控制走串口/API
第四优先级：如果摄像头可输出 H264/H265，再接 Q6A 硬解 pipeline
```
