"""
摄像头配置文件管理。

从 config/camera_profiles.yaml 加载预设配置。
"""

import os
import yaml


# 默认配置
DEFAULT_PROFILES = {
    'yolo_clear': {
        'description': '高清晰度 NPU YOLO 模式',
        'width': 1280, 'height': 720,
        'fourcc': 'MJPG', 'fps': 60,
        'expected_fps': 35,
    },
    'e2025_fast': {
        'description': '低延迟 E2025 传统视觉模式',
        'width': 640, 'height': 480,
        'fourcc': 'MJPG', 'fps': 200,
        'expected_fps': 100,
    },
}


def load_profiles(config_path=None):
    """加载摄像头配置文件。

    Args:
        config_path: YAML 配置文件路径，默认 config/camera_profiles.yaml

    Returns:
        配置字典。
    """
    if config_path is None:
        config_path = os.path.expanduser(
            "~/q6a_vision_setup/config/camera_profiles.yaml")

    if os.path.isfile(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f) or {}

    return DEFAULT_PROFILES


def get_profile(name, config_path=None):
    """获取指定名称的摄像头配置。

    支持环境变量覆盖：
      Q6A_CAMERA_DEVICE, Q6A_CAMERA_WIDTH, Q6A_CAMERA_HEIGHT,
      Q6A_CAMERA_FOURCC, Q6A_CAMERA_FPS

    Returns:
        配置字典。
    """
    profiles = load_profiles(config_path)
    profile = profiles.get(name, DEFAULT_PROFILES.get(name, {}))

    # 环境变量覆盖
    env_map = {
        'Q6A_CAMERA_DEVICE': 'device',
        'Q6A_CAMERA_WIDTH': ('width', int),
        'Q6A_CAMERA_HEIGHT': ('height', int),
        'Q6A_CAMERA_FOURCC': 'fourcc',
        'Q6A_CAMERA_FPS': ('fps', float),
    }
    for env_key, target in env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if isinstance(target, tuple):
                profile[target[0]] = target[1](val)
            else:
                profile[target] = val

    return profile
