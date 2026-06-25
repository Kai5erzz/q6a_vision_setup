# 黄色色块识别

从 Radxa Q6A 的黄色色块例子移植，使用 HSV 阈值 + 形态学 + 最大轮廓选择。

默认摄像头路径为 GStreamer 高速采集：

```bash
cd ~/jetson_vision_setup
python3 apps/yellow_block/app.py --device /dev/video0
```

Web:

```text
http://<jetson-ip>:8094
```

常用参数：

```bash
python3 apps/yellow_block/app.py \
  --device /dev/video0 \
  --width 640 --height 480 --fps 400 \
  --h-min 22 --h-max 40 --s-min 80 --v-min 100 \
  --min-area 100
```

串口输出：

```bash
python3 apps/yellow_block/app.py --serial-port /dev/ttyUSB0 --baud 115200
```

payload:

```text
<Bfff = msg_id(0x10), err_x, err_y, confidence
```
