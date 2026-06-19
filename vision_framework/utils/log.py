"""
日志工具。
"""

import logging
import sys


def setup_logger(name="vision", level=logging.INFO, fmt=None):
    """创建并配置 logger。

    Args:
        name:  logger 名称
        level: 日志级别
        fmt:   格式字符串

    Returns:
        logging.Logger 实例
    """
    if fmt is None:
        fmt = "[%(asctime)s] %(name)s %(levelname)s: %(message)s"
        datefmt = "%H:%M:%S"
    else:
        datefmt = None

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        logger.addHandler(handler)

    logger.setLevel(level)
    return logger


# 默认 logger
log = setup_logger()
