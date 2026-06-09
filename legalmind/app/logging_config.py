import sys

from loguru import logger

from app.config import get_settings


def configure_logging() -> None:
    settings = get_settings()
    logger.remove()

    if settings.environment == "production":
        logger.add(
            sys.stdout,
            serialize=True,
            level="INFO",
        )
    else:
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{extra[path]}</cyan> | "
            "<level>{message}</level>",
            level="DEBUG",
            filter=lambda record: "path" in record["extra"],
        )
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<level>{message}</level>",
            level="INFO",
            filter=lambda record: "path" not in record["extra"],
        )
