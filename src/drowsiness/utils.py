"""Small shared helpers: reproducibility, logging and JSON output."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # TensorFlow is optional for parts of the package (e.g. unit tests)
        import tensorflow as tf

        tf.random.set_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:  # older TF or unsupported op -> not fatal
            pass
    except ImportError:
        pass


def get_logger(name: str = "drowsiness") -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def save_json(data: dict, path: str | Path) -> None:
    """Write a dict as pretty JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=float)
