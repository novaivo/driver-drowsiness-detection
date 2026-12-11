"""Export a trained Keras model to TensorFlow Lite for fast CPU inference.

The webcam app prefers the ``.tflite`` file: it is ~4x smaller, starts quickly
and does not depend on the exact Keras version used for training (useful when
training on Colab and running the demo on a laptop).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import tensorflow as tf


def export_tflite(model: tf.keras.Model, out_path: str | Path, quantize: bool = True) -> Path:
    """Convert ``model`` to TFLite (dynamic-range quantised by default)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:  # Keras 3 path: export a SavedModel first, then convert
        with tempfile.TemporaryDirectory() as tmp:
            model.export(tmp, verbose=False) if _accepts_verbose(model) else model.export(tmp)
            converter = tf.lite.TFLiteConverter.from_saved_model(tmp)
            tflite = _convert(converter, quantize)
    except (AttributeError, TypeError):  # Keras 2 path
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite = _convert(converter, quantize)
    out_path.write_bytes(tflite)
    return out_path


def _convert(converter, quantize: bool) -> bytes:
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()


def _accepts_verbose(model) -> bool:
    import inspect

    try:
        return "verbose" in inspect.signature(model.export).parameters
    except (TypeError, ValueError):
        return False
