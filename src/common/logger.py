"""Logging chung cho pipeline: mỗi lần chạy ghi một file logs/<name>_YYYYMMDD_HHMMSS.log và in ra console."""

from __future__ import annotations

import logging
import os
from datetime import datetime

LOG_DIR = "logs"


def get_logger(name: str = "pipeline") -> logging.Logger:
    """Trả logger đã cấu hình (console + file trong LOG_DIR). Gọi lại nhiều lần trả về cùng logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False

    os.makedirs(LOG_DIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = logging.FileHandler(
        os.path.join(LOG_DIR, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"),
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger
