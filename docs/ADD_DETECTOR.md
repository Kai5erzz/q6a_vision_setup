# 如何添加自定义检测器

## 解决什么问题

当你需要为新的电赛题目或机器人任务添加视觉检测功能时，
按照本指南创建一个自定义检测器并集成到框架中。

## 最小可运行示例

### 1. 创建检测器文件

在 `apps/your_task/detector.py` 中创建检测器：

```python
import cv2
import numpy as np
from vision_framework.detection.base import DetectorBase, DetectionResult

class MyDetector(DetectorBase):
    name = "my_detector"

    def __init__(self, config=None):
        self.config = config or {}

    def detect(self, frame, timestamp=None):
        """
        输入:
            frame: OpenCV BGR 图像 (numpy array)
            timestamp: 可选时间戳

        输出:
            DetectionResult 对象
        """
        h, w = frame.shape[:2]

        # 在这里实现你的检测逻辑
        # ...

        return DetectionResult(
            ok=True,                # 是否检测到目标
            target_x=320,           # 目标中心 x
            target_y=240,           # 目标中心 y
            confidence=0.95,        # 置信度 (0.0~1.0)
            bbox=(300, 220, 340, 260),  # 可选，目标框 (x1,y1,x2,y2)
            extra={                 # 可选，用户自定义信息
                "area": 1234,
                "mode": "tracking",
            },
        )
```

### 2. DetectionResult 推荐字段

| 字段        | 类型    | 说明                    |
|-------------|---------|-------------------------|
| ok          | bool    | 是否检测到目标          |
| target_x    | float   | 目标中心 x（像素坐标）  |
| target_y    | float   | 目标中心 y（像素坐标）  |
| confidence  | float   | 置信度 (0.0~1.0)        |
| bbox        | tuple   | 目标框 (x1,y1,x2,y2)   |
| extra       | dict    | 用户自定义扩展信息      |

`extra` 字典可以放任何你需要的信息，比如：
- `area`: 面积
- `mask`: 二值化掩码（用于调试显示）
- `detect_ms`: 检测耗时
- `class_name`: 类别名称
- 任何其他数据

### 3. 创建应用入口

在 `apps/your_task/app.py` 中：

```python
import sys, os
sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))

from detector import MyDetector
from vision_framework.runtime.vision_loop import VisionLoop

def main():
    detector = MyDetector()

    loop = VisionLoop(
        detector=detector,
        camera_device=None,     # None = 自动检测
        camera_width=640,
        camera_height=480,
        headless=True,
    )
    loop.run()

if __name__ == "__main__":
    main()
```

## 用户需要修改哪里

如果你要添加一个新的视觉任务，推荐修改这 4 个地方：

1. **`apps/your_task/detector.py`** — 检测逻辑（必须）
2. **`apps/your_task/app.py`** — 主程序入口（按需修改）
3. **`apps/your_task/config.yaml`** — 参数配置（按需修改）
4. **`scripts/start_your_task.sh`** — 启动脚本（可选）

## 注册检测器（可选）

如果你希望通过 `create_detector("my_detector")` 创建检测器，
可以在 `app.py` 中注册：

```python
from vision_framework.detection.factory import register_detector
from detector import MyDetector

register_detector("my_detector", MyDetector)

# 之后就可以用工厂创建
from vision_framework.detection.factory import create_detector
detector = create_detector("my_detector")
```

## 如何画 overlay

检测器只负责检测，画图可以单独写：

```python
from vision_framework.utils.draw import draw_detection

# 在回调中
def on_result(frame, result, fps):
    vis = draw_detection(frame, result)
    # vis 可以显示或发送到 Web
```

或者自定义绘图：

```python
import cv2

def my_draw(frame, result):
    vis = frame.copy()
    if result.ok:
        cx, cy = int(result.target_x), int(result.target_y)
        cv2.circle(vis, (cx, cy), 20, (0, 255, 0), 2)
        if result.bbox:
            x1, y1, x2, y2 = result.bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return vis
```

## 如何测试

### 运行最小示例

```bash
cd ~/q6a_vision_setup
source venv/bin/activate
python examples/minimal_detector.py
```

### 静态图像测试

```python
import cv2
from detector import MyDetector

detector = MyDetector()
frame = cv2.imread("test_images/test.jpg")
result = detector.detect(frame)
print(result.to_dict())
```

### 性能测试

```python
import time, cv2
from detector import MyDetector

detector = MyDetector()
frame = cv2.imread("test_images/test.jpg")

t0 = time.monotonic()
for _ in range(100):
    detector.detect(frame)
elapsed = time.monotonic() - t0
print(f"100 次检测耗时: {elapsed:.3f}s, 平均 {elapsed/100*1000:.1f}ms/帧")
```

## 常见错误

| 错误 | 原因 | 解决 |
|------|------|------|
| `ImportError: No module named 'vision_framework'` | 路径不对 | `sys.path.insert(0, os.path.expanduser("~/q6a_vision_setup"))` |
| `detect() 返回 None` | 必须返回 DetectionResult | 确保所有分支都返回 DetectionResult |
| 检测结果不稳定 | 帧间跳动大 | 在 extra 中添加时间平滑逻辑 |
| 检测太慢 | 算法复杂度高 | 降低分辨率或使用 fast_mode |

## 调试方法

1. **打印检测结果**：
   ```python
   result = detector.detect(frame)
   print(result.to_dict())
   ```

2. **显示中间结果**（如 mask）：
   ```python
   result = detector.detect(frame)
   if 'mask' in result.extra:
       cv2.imshow("mask", result.extra['mask'])
   ```

3. **使用 Web 预览**：
   ```python
   from vision_framework.web.mjpeg import MjpegStream
   from vision_framework.web.dashboard import create_dashboard_app
   # 参考 apps/yellow_block/app.py
   ```
