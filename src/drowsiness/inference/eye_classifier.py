"""Thin wrapper that runs the trained eye-state model (.tflite or .keras)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class EyeClassifier:
    """Predict ``[p_closed, p_open]`` for 64x64x1 eye crops in [0, 1].

    ``.tflite`` is preferred for the live app (fast, version-independent);
    ``.keras`` works too and is used for Grad-CAM / evaluation.
    """

    def __init__(self, model_path: str | Path):
        self.path = Path(model_path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.path}\nTrain it first (see README) or copy the "
                "trained .tflite/.keras file from Colab into the models/ folder."
            )
        if self.path.suffix == ".tflite":
            try:
                self._init_tflite()
                return
            except Exception as err:  # e.g. TFLite interpreter removed in a future TF
                keras_path = self.path.with_suffix(".keras")
                if not keras_path.exists():
                    raise
                print(f"TFLite unavailable ({err}); using {keras_path.name}")
                self.path = keras_path
        self._init_keras()

    def _init_keras(self) -> None:
        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.path)
        self.kind = "keras"
        self.img_size = int(self.model.input_shape[1])

    def _init_tflite(self) -> None:
        try:  # new standalone runtime, if installed
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import warnings

            import tensorflow as tf

            warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
            Interpreter = tf.lite.Interpreter
        self.interp = Interpreter(model_path=str(self.path), num_threads=2)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.kind = "tflite"
        self.img_size = int(self.inp["shape"][1])

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        """x: (N, H, W, 1) float32 in [0, 1] -> (N, 2) probabilities."""
        x = np.asarray(x, dtype=np.float32)
        if self.kind == "keras":
            return np.asarray(self.model(x, training=False))
        out = []
        for i in range(len(x)):  # TFLite model has a fixed batch size of 1
            self.interp.set_tensor(self.inp["index"], x[i:i + 1])
            self.interp.invoke()
            out.append(self.interp.get_tensor(self.out["index"])[0])
        return np.stack(out)

    def p_closed(self, crops: list[np.ndarray]) -> float:
        """Average closed-eye probability over the given eye crops (left + right)."""
        if not crops:
            return float("nan")
        probs = self.predict_batch(np.stack(crops))
        return float(probs[:, 0].mean())
