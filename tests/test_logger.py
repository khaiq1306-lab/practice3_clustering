"""Test cho src/common/logger.py."""

import os

from src.common.logger import LOG_DIR, get_logger


def test_get_logger_ghi_ra_file_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # để không ghi log vào thư mục project khi test
    log = get_logger("test_run")
    assert log is get_logger("test_run")  # gọi lại trả về cùng logger

    log.info("xử lý dữ liệu xong")
    for handler in log.handlers:
        handler.flush()

    files = [f for f in os.listdir(LOG_DIR) if f.startswith("test_run_") and f.endswith(".log")]
    assert len(files) == 1
    with open(os.path.join(LOG_DIR, files[0]), encoding="utf-8") as f:
        content = f.read()
    assert "[INFO]" in content
    assert "xử lý dữ liệu xong" in content
