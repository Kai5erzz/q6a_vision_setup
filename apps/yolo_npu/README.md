# NPU YOLO 检测应用

## 功能

使用 Q6A 的 NPU 加速运行 YOLOv8 目标检测。
支持人体检测过滤和串口输出。

## 运行

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

# 默认运行
python apps/yolo_npu/app.py

# 仅检测人体
python apps/yolo_npu/app.py --person-only

# 带串口输出
python apps/yolo_npu/app.py --person-only --port /dev/ttyMSM0
```

## 依赖

- qai_appbuilder 2.38.0
- QAIRT SDK
- NPU 驱动已启用

## 检测器说明

YoloNpuDetector 使用 QNN 后端在 NPU 上运行 YOLOv8 模型，
比 CPU 推理快 5-10 倍。

详细实现见 `vision_app/npu_yolo_detector.py`。
