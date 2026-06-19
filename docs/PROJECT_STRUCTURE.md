# 项目结构说明

## 总体结构

```
~/q6a_vision_setup/
├── vision_framework/          # 通用视觉框架核心
├── apps/                      # 具体视觉应用
├── examples/                  # 用户学习示例
├── scripts/                   # 启动脚本
├── docs/                      # 文档
├── config/                    # 配置文件
├── tests/                     # 测试
├── comm/                      # [旧版] 串口通信库
├── vision_app/                # [旧版] 视觉应用
├── tools/                     # 工具脚本
└── README.md                  # 项目入口
```

## vision_framework/ — 通用框架核心

```
vision_framework/
├── __init__.py
├── camera/                    # 摄像头相关
│   ├── camera_utils.py        # 摄像头自动检测和打开
│   ├── camera_profiles.py     # 摄像头配置管理
│   └── highspeed_camera.py    # 高速摄像头扫描
├── detection/                 # 检测器接口和内置检测器
│   ├── base.py                # DetectorBase / DetectionResult
│   ├── factory.py             # create_detector() / register_detector()
│   ├── color_blob.py          # HSV 色块检测
│   ├── yellow_block.py        # 黄色色块检测
│   ├── yolo.py                # YOLO 目标检测
│   ├── aruco.py               # ArUco 标记检测
│   └── apriltag.py            # AprilTag 标记检测
├── comm/                      # 通用二进制串口协议
│   ├── crc16.py               # CRC-16/CCITT-FALSE
│   ├── protocol.py            # 帧壳编解码 + StreamParser
│   └── serial_link.py         # 高层串口收发接口
├── runtime/                   # 通用运行循环
│   ├── vision_loop.py         # 摄像头 → 检测器 → 回调
│   └── app_config.py          # 配置管理
├── web/                       # Web 预览/调试组件
│   ├── mjpeg.py               # MJPEG 流生成
│   ├── dashboard.py           # Flask 调试面板
│   └── overlay.py             # 叠加层工具
└── utils/                     # 通用工具
    ├── fps.py                 # FPS 计数器
    ├── draw.py                # 绘图工具
    └── log.py                 # 日志工具
```

## apps/ — 具体视觉应用

```
apps/
├── yellow_block/              # 黄色色块检测
│   ├── app.py                 # 主程序入口
│   ├── config.yaml            # 配置文件
│   └── README.md
├── e2025_target/              # E2025 靶纸检测
│   ├── app.py
│   ├── config.yaml
│   └── README.md
└── yolo_npu/                  # NPU YOLO 检测
    ├── app.py
    ├── config.yaml
    └── README.md
```

## examples/ — 用户学习示例

```
examples/
├── minimal_detector.py        # 最小检测器示例
├── minimal_serial_send.py     # 最小串口发包示例
├── minimal_serial_recv.py     # 最小串口收包示例
├── custom_payload_protocol.py # 自定义 payload 示例
└── custom_app_template/       # 自定义应用模板
    ├── app.py
    ├── detector.py
    ├── config.yaml
    └── README.md
```

## scripts/ — 启动脚本

```
scripts/
├── start_yellow_block.sh      # 启动黄色色块检测
├── start_web_e2025.sh         # 启动 E2025 Web 面板
├── start_web_npu.sh           # 启动 NPU YOLO Web 面板
├── list_cameras.sh            # 列出摄像头
├── list_highspeed_camera_modes.sh  # 列出高帧率模式
├── yellow_tracker_serial_hs.py    # 高速黄色追踪+串口
├── track_packet_receiver.py       # 串口接收测试
└── ...
```

## docs/ — 文档

```
docs/
├── README.md                  # 总说明
├── QUICK_START.md             # 快速开始
├── PROJECT_STRUCTURE.md       # 项目结构说明（本文件）
├── ADD_DETECTOR.md            # 如何添加检测器
├── ADD_SERIAL_PACKET.md       # 如何添加串口 payload
├── ADD_WEB_PANEL.md           # 如何添加 Web 调试界面
└── PROTOCOL.md                # 通用二进制协议说明
```

## 旧版目录（保留兼容）

```
comm/                          # 旧版串口通信库
├── protocol.py                # 旧版协议（SOF 0xAA 0x55）
├── messages.py                # 旧版消息类型定义
├── serial_link.py             # 旧版串口链路
└── crc16.py

vision_app/                    # 旧版视觉应用
├── detectors.py               # 旧版检测器集合
├── e2025_detector.py          # E2025 靶纸检测器
├── npu_yolo_detector.py       # NPU YOLO 检测器
├── web_*.py                   # 旧版 Web 面板
└── ...
```

## 新旧关系

- `vision_framework/` 是新框架，推荐新项目使用
- `comm/` 和 `vision_app/` 是旧版代码，仍然可以正常使用
- `apps/` 中的应用同时使用新框架和旧版检测器
- 旧版 `comm/protocol.py` 使用 SOF `0xAA 0x55` + VERSION + MSG_ID + SEQ 等字段
- 新版 `vision_framework/comm/protocol.py` 使用 SOF `0xA5 0x5A` + LEN + PAYLOAD + CRC + EOF
- 两套协议互不兼容，但可以共存
