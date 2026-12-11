"""Model definitions.

Two models are compared in this project:

1. ``build_cnn``       - a small custom CNN trained from scratch (the proposal's model)
2. ``build_mobilenet`` - MobileNetV2 pre-trained on ImageNet, fine-tuned (transfer learning)

Both take a 64x64x1 grayscale eye crop in [0, 1] and output softmax
probabilities for the two classes ``[closed, open]``.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

# Name of the last convolutional feature map in each model (used by Grad-CAM)
GRADCAM_LAYER = {"cnn": "last_conv", "mobilenet": "out_relu"}


def build_cnn(img_size: int = 64, filters=(32, 64, 128), dense_units: int = 128,
              dropout: float = 0.4) -> tf.keras.Model:
    """Custom CNN: [Conv-BN-ReLU x2 -> MaxPool] blocks -> GAP -> Dense -> Softmax.

    Global average pooling (instead of a large Flatten) keeps the parameter
    count low (~0.3 M), which reduces over-fitting and makes webcam inference fast.
    """
    inputs = layers.Input((img_size, img_size, 1), name="eye")
    x = inputs
    for i, f in enumerate(filters):
        last_block = i == len(filters) - 1
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}_a")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}_a")(x)
        x = layers.ReLU(name=f"relu{i}_a")(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}_b")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}_b")(x)
        x = layers.ReLU(name="last_conv" if last_block else f"relu{i}_b")(x)
        x = layers.MaxPooling2D(name=f"pool{i}")(x)
        x = layers.Dropout(0.1 * (i + 1), name=f"drop{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    outputs = layers.Dense(2, activation="softmax", name="eye_state")(x)
    return models.Model(inputs, outputs, name="custom_cnn")


def build_mobilenet(img_size: int = 64, input_size: int = 96, alpha: float = 0.35,
                    weights: str | None = "imagenet") -> tuple[tf.keras.Model, tf.keras.Model]:
    """MobileNetV2 transfer-learning model.

    The grayscale crop is upscaled to ``input_size``, copied into 3 channels and
    rescaled to [-1, 1] as MobileNetV2 expects. Returns ``(model, base)`` so the
    caller can freeze / unfreeze the backbone.
    """
    inputs = layers.Input((img_size, img_size, 1), name="eye")
    x = layers.Resizing(input_size, input_size, name="upscale")(inputs)
    x = layers.Concatenate(name="to_rgb")([x, x, x])
    x = layers.Rescaling(2.0, offset=-1.0, name="to_minus1_1")(x)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(input_size, input_size, 3), include_top=False,
        weights=weights, alpha=alpha, input_tensor=x,
    )
    y = layers.GlobalAveragePooling2D(name="gap")(base.output)
    y = layers.Dropout(0.3, name="head_dropout")(y)
    outputs = layers.Dense(2, activation="softmax", name="eye_state")(y)
    model = models.Model(inputs, outputs, name="mobilenetv2_transfer")
    return model, base


def build_model(name: str, cfg: dict, pretrained: bool = True):
    """Factory used by training/evaluation. Returns (model, base_or_None)."""
    img = cfg["data"]["img_size"]
    if name == "cnn":
        m = cfg["models"]["cnn"]
        return build_cnn(img, tuple(m["filters"]), m["dense_units"], m["dropout"]), None
    if name == "mobilenet":
        m = cfg["models"]["mobilenet"]
        return build_mobilenet(img, m["input_size"], m["alpha"], m.get("weights", "imagenet") if pretrained else None)
    raise ValueError(f"Unknown model {name!r}; choose 'cnn' or 'mobilenet'")
