"""
Logging module for Enterprise Document Intelligence.

Configures loguru as the single structured logging solution across the
entire application. Replaces Python's built-in logging with a pre-configured
logger that writes to stderr with colorized output and to a rotating log file.
"""

import sys

from loguru import logger

from src.config.settings import get_settings


def setup_logger() -> logger.__class__:
    """
    Configure and return the application-wide loguru logger.

    Removes any default handlers, then adds:
      - A stderr handler with colorized, structured format.
      - A rotating file handler that caps at 10 MB per file and retains 7 days.

    The log level is read from the application settings (LOG_LEVEL env var).

    Returns:
        logger: The configured loguru logger instance.
    """
    settings = get_settings()

    # Remove default loguru handler to avoid duplicate output
    logger.remove()

    # Structured format shared by all handlers
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # Console handler — colorized output to stderr
    logger.add(
        sys.stderr,
        format=log_format,
        level=settings.LOG_LEVEL,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # File handler — rotating log file
    logger.add(
        "logs/enterprise_rag.log",
        format=log_format,
        level=settings.LOG_LEVEL,
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        backtrace=True,
        diagnose=False,  # disable variable inspection in file logs for security
    )

    logger.info("Logger initialized | level={}", settings.LOG_LEVEL)

    return logger


# Initialize the logger on module import so every file that does
# `from src.utils.logger import logger` gets a ready-to-use instance.
setup_logger()
