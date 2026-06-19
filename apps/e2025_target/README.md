# E2025 靶纸检测应用

## 功能

检测 E2025 电赛题目中的 A4 靶纸，识别黑色边框、同心圆环线、中心圆点和激光点。

## 运行

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

# 默认运行
python apps/e2025_target/app.py

# 快速模式
python apps/e2025_target/app.py --fast-mode

# 仅检测靶纸（不检测激光）
python apps/e2025_target/app.py --target-only
```

## 依赖

- OpenCV
- 摄像头（推荐 640x480 MJPG 200fps 模式）

## 检测器说明

E2025Detector 是一个复杂的靶纸检测器，包含：
- 多候选边框检测与评分
- 透视校正后的同心圆环追踪
- 目标稳定器（自适应 EMA 平滑）
- ACQUIRE/TRACK 状态机

详细实现见 `vision_app/e2025_detector.py`。
