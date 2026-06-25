"""
Logging utilities for the Telco Troubleshooting SLM project.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(log_dir: str = "./logs", level: str = "INFO"):
    """Setup logging configuration."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Remove default handler
    logger.remove()
    
    # Console handler with colors
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
        level=level,
        colorize=True
    )
    
    # File handler
    logger.add(
        log_path / "app_{time:YYYY-MM-DD}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level=level,
        rotation="10 MB",
        retention="7 days",
        compression="zip"
    )
    
    # Training-specific log
    logger.add(
        log_path / "training_{time:YYYY-MM-DD}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="DEBUG",
        filter=lambda record: "training" in record["extra"].get("module", ""),
        rotation="50 MB",
        retention="30 days"
    )
    
    return logger


def get_logger(module: str = "general"):
    """Get a logger instance with module context."""
    return logger.bind(module=module)
