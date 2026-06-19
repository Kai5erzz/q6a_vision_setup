# 快速开始

## 环境准备

```bash
# 进入项目目录
cd ~/q6a_vision_setup

# 激活 Python 虚拟环境
source venv/bin/activate
```

## 查看摄像头

```bash
# 列出所有摄像头设备
bash scripts/list_cameras.sh

# 查看支持的高帧率模式
bash scripts/list_highspeed_camera_modes.sh
```

## 启动黄色色块检测

```bash
# Web 预览模式
bash scripts/start_yellow_block.sh

# 或直接运行
python apps/yellow_block/app.py --device /dev/video2
```

## 启动高速黄色追踪 + 串口发送

```bash
# 高帧率模式 + 串口输出
python scripts/yellow_tracker_serial_hs.py --port /dev/ttyMSM0 --baud 115200
```

## 串口接收测试

```bash
# 接收端（另一台电脑通过 USB 转串口连接）
python scripts/track_packet_receiver.py --port /dev/ttyUSB0 --baud 115200
```

## 浏览器访问

启动 Web 预览后，在浏览器中访问：

```
http://<Q6A_IP>:8094    # 黄色色块检测面板
http://<Q6A_IP>:8095    # 高速追踪面板
```

将 `<Q6A_IP>` 替换为 Q6A 开发板的实际 IP 地址。

查看 IP 地址：
```bash
hostname -I
```

## 运行示例

```bash
# 最小检测器示例
python examples/minimal_detector.py

# 自定义 payload 协议示例
python examples/custom_payload_protocol.py

# 串口发送示例
python examples/minimal_serial_send.py --port /dev/ttyUSB0

# 串口接收示例
python examples/minimal_serial_recv.py --port /dev/ttyUSB0
```

## 运行测试

```bash
# 运行协议测试
python -m pytest tests/test_comm_protocol.py -v

# 运行新框架协议测试
python -m pytest tests/test_stream_parser.py -v
```

## 添加自己的视觉任务

1. 复制模板：
   ```bash
   cp -r examples/custom_app_template apps/my_task
   ```

2. 修改检测器：
   ```bash
   vim apps/my_task/detector.py
   ```

3. 运行：
   ```bash
   python apps/my_task/app.py
   ```

详细说明见：
- `docs/ADD_DETECTOR.md` — 如何添加检测器
- `docs/ADD_SERIAL_PACKET.md` — 如何添加串口 payload
- `docs/ADD_WEB_PANEL.md` — 如何添加 Web 调试界面
