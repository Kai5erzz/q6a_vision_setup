# 自定义应用模板

## 如何使用

1. 复制此目录：
   ```bash
   cp -r examples/custom_app_template apps/my_task
   ```

2. 修改 `detector.py`，实现你的检测逻辑

3. 修改 `config.yaml`，配置摄像头和串口参数

4. 修改 `app.py`，添加你需要的功能（Web 预览、串口发送等）

5. 运行：
   ```bash
   python apps/my_task/app.py
   ```

## 需要修改的文件

| 文件 | 说明 |
|------|------|
| `detector.py` | 检测逻辑（必须修改） |
| `config.yaml` | 参数配置（按需修改） |
| `app.py` | 主程序入口（按需修改） |

## 检测器接口

```python
from vision_framework.detection.base import DetectorBase, DetectionResult

class MyDetector(DetectorBase):
    name = "my_detector"

    def detect(self, frame, timestamp=None) -> DetectionResult:
        # frame: OpenCV BGR 图像
        # 返回: DetectionResult
        return DetectionResult(
            ok=True,           # 是否检测到
            target_x=320,      # 目标中心 x
            target_y=240,      # 目标中心 y
            confidence=0.95,   # 置信度
            bbox=(x1,y1,x2,y2),  # 可选
            extra={},          # 可选，自定义信息
        )
```
