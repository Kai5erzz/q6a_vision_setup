"""
应用配置管理。

支持 YAML 配置文件和命令行参数。
"""

import os
import yaml


def load_config(config_path):
    """加载 YAML 配置文件。

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典。
    """
    if not os.path.isfile(config_path):
        print(f"[WARNING] 配置文件未找到: {config_path}，使用默认配置")
        return {}

    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def merge_config(defaults, overrides):
    """合并配置（overrides 覆盖 defaults）。

    Args:
        defaults:   默认配置字典
        overrides:  覆盖配置字典

    Returns:
        合并后的配置字典。
    """
    result = dict(defaults)
    for k, v in overrides.items():
        if v is not None:
            result[k] = v
    return result
