"""
Утилиты логирования.
"""
import logging
from utils.config import LOG_FORMAT, LOG_LEVEL, LOGS_DIR


def setup_logging():
    """Настройка логирования."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8"),
        ],
    )
