import logging
import os
import shutil
import sys
from datetime import datetime


def rotate_and_setup(log_dir: str, archive_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(archive_dir, exist_ok=True)

    log_path = os.path.join(log_dir, "multi_agent_system.log")
    if os.path.exists(log_path) and os.path.getsize(log_path) > 5_000_000:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.move(log_path, os.path.join(archive_dir, f"multi_agent_system_{stamp}.log"))

    root = logging.getLogger()
    if root.handlers:
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
