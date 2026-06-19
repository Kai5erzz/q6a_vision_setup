# 黄色色块检测应用

## 功能

在 HSV 空间检测黄色色块，输出目标中心坐标和误差。
支持 Web 实时预览和串口二进制发送。

## 运行

```bash
cd ~/q6a_vision_setup
source venv/bin/activate

# 默认参数运行
python apps/yellow_block/app.py

# 指定摄像头和串口
python apps/yellow_block/app.py --device /dev/video2 --port /dev/ttyMSM0 --baud 115200

# 无 Web 模式
python apps/yellow_block/app.py --no-web
```

## Web 访问

```
http://<Q6A_IP>:8094
```

## 串口 Payload 格式

本应用发送的 payload 格式（用户自定义，非框架强制）：

```
偏移  字节数  类型     字段      说明
0     1      uint8    msg_id    消息类型，固定 0x10
1     4      float32  err_x     x 误差（目标x - 画面中心x，正=偏右，负=偏左）
5     4      float32  err_y     y 误差（目标y - 画面中心y，正=偏下，负=偏上）
9     4      float32  conf      置信度 0.0~1.0
```

总长度: 13 字节

err_x/err_y 单位为像素，以画面中心为原点。例如 640×480 画面中目标在 (400, 200)，则 err_x=80, err_y=-40。

## 配置

见 `config.yaml`。
