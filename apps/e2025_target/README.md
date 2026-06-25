# 电赛 E 题靶纸识别

从 Radxa Q6A 的 `E2025Detector` 移植，保留原算法主体，并通过 Jetson 框架适配高速摄像头、Web 和串口。

默认检测内容：

- 黑色外框 / 白色靶纸
- 同心环
- 靶心
- 稳定跟踪与保持

运行：

```bash
cd ~/jetson_vision_setup
python3 apps/e2025_target/app.py --device /dev/video0
```

Web:

```text
http://<jetson-ip>:8095
```

快速模式：

```bash
python3 apps/e2025_target/app.py --device /dev/video0 --fast-mode
```

同时检测激光点：

```bash
python3 apps/e2025_target/app.py --device /dev/video0 --with-laser
```

串口输出：

```bash
python3 apps/e2025_target/app.py --serial-port /dev/ttyUSB0 --baud 115200
```

payload:

```text
<Bfff = msg_id(0x10), target_x, target_y, confidence
```
