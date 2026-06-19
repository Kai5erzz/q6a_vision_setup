"""
检测器工厂：注册和创建检测器。

用户可以通过 register_detector() 注册自己的检测器，
然后通过 create_detector(name) 创建实例。

用法：
    from vision_framework.detection import create_detector, register_detector

    # 使用内置检测器
    detector = create_detector("yellow_block")

    # 注册自定义检测器
    register_detector("my_detector", MyDetector)
    detector = create_detector("my_detector")
"""

from typing import Dict, Type, Any

# 全局检测器注册表
_REGISTRY: Dict[str, Type] = {}


def register_detector(name: str, cls: Type):
    """注册一个检测器类。

    Args:
        name: 检测器名称（创建时使用的字符串标识）
        cls:  检测器类（必须继承 DetectorBase 或至少实现 detect() 方法）
    """
    _REGISTRY[name] = cls


def create_detector(name: str, **kwargs):
    """根据名称创建检测器实例。

    内置检测器：
      - "color_blob" / "color"    : HSV 色块检测
      - "yellow_block" / "yellow" : 黄色色块检测
      - "yolo"                    : YOLO 目标检测（CPU）
      - "yolo_person"             : YOLO 人体检测
      - "hog_person"              : HOG 人体检测（备用）
      - "aruco"                   : ArUco 标记检测
      - "apriltag"                : AprilTag 标记检测

    用户自定义检测器需先调用 register_detector() 注册。

    Args:
        name:    检测器名称
        **kwargs: 传递给检测器构造函数的参数

    Returns:
        检测器实例。

    Raises:
        ValueError: 未知检测器名称。
    """
    # 优先查注册表
    if name in _REGISTRY:
        return _REGISTRY[name](**kwargs)

    # 内置检测器延迟导入（避免不必要的依赖）
    _load_builtins()

    if name in _REGISTRY:
        return _REGISTRY[name](**kwargs)

    available = ", ".join(sorted(_REGISTRY.keys()))
    raise ValueError(
        f"未知检测器: {name!r}。可用检测器: {available}\n"
        f"如需添加自定义检测器，请调用 register_detector() 注册。")


def _load_builtins():
    """延迟加载内置检测器到注册表。"""
    if _REGISTRY:
        return  # 已加载

    try:
        from vision_framework.detection.color_blob import ColorBlobDetector
        register_detector("color_blob", ColorBlobDetector)
        register_detector("color", ColorBlobDetector)
    except ImportError:
        pass

    try:
        from vision_framework.detection.yellow_block import YellowBlockDetector
        register_detector("yellow_block", YellowBlockDetector)
        register_detector("yellow", YellowBlockDetector)
    except ImportError:
        pass

    try:
        from vision_framework.detection.yolo import YoloDetector, YoloPersonDetector
        register_detector("yolo", YoloDetector)
        register_detector("yolo_person", YoloPersonDetector)
    except ImportError:
        pass

    try:
        from vision_framework.detection.aruco import ArucoDetector
        register_detector("aruco", ArucoDetector)
    except ImportError:
        pass

    try:
        from vision_framework.detection.apriltag import AprilTagDetector
        register_detector("apriltag", AprilTagDetector)
    except ImportError:
        pass

    # PlaceholderDetector（测试用）
    try:
        from vision_framework.detection.color_blob import PlaceholderDetector
        register_detector("placeholder", PlaceholderDetector)
    except ImportError:
        pass
