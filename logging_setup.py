"""Shared logging configuration. Call setup_logging() once, in an entry point."""
import logging
import sys
from logging.handlers import RotatingFileHandler

import config

def setup_logging(console_level = logging.INFO, logfile = "rag.log"):
    """Configure the root logger once. Safe to call repeatedly."""
    root = logging.getLogger()
    if root.handlers:           # Streamlit re-runs scripts; do not stack handlers
        return root

    config.LOG_DIR.mkdir(exist_ok=True)
    root.setLevel(logging.DEBUG)    # handlers decide what is actually emitted

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)-20s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stderr)  # stderr keeps stdout clean
    console.setLevel(console_level)
    console.setFormatter(formatter)

    to_file = RotatingFileHandler(
        config.LOG_DIR / logfile,
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8"
    )
    to_file.setLevel(logging.DEBUG)               # the file keeps everything
    to_file.setFormatter(formatter)

    root.addHandler(console)
    root.addHandler(to_file)

    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root