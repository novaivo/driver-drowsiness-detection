"""Grad-CAM: show which pixels the network used to decide "open" or "closed".

Usage::

    python -m drowsiness.evaluation.gradcam --model cnn --n 12

Saves ``results/<model>/gradcam.png``: a grid of test images (half correct,
half mistakes when available) with the heat-map overlaid. A good model should
focus on the eyelid / iris region, not on eyebrows, glasses frames or background.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017.
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from ..config import add_config_args, load_config, resolve
from ..data.dataset import CLASS_NAMES, make_dataset
from ..models.architectures import GRADCAM_LAYER
from .evaluate import load_test_samples


def gradcam_heatmap(model: tf.keras.Model, image: np.ndarray, layer_name: str,
                    class_index: int | None = None) -> tuple[np.ndarray, int]:
    """Return a [0,1] heat-map (same H x W as ``image``) and the explained class."""
    conv_layer = model.get_layer(layer_name)
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])
    x = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))            # importance of each channel
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cam, class_index


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = cv2.cvtColor((gray.squeeze() * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)


def run(model_name: str, cfg: dict, n: int = 12) -> str:
    out_dir = resolve(cfg["paths"]["results_dir"]) / model_name
    model = tf.keras.models.load_model(resolve(cfg["paths"]["models_dir"]) / f"{model_name}.keras")
    samples = load_test_samples(out_dir)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(samples), size=min(len(samples), 400), replace=False)
    subset = [samples[i] for i in idx]
    ds = make_dataset(subset, cfg["data"]["img_size"], 64, False, False, cfg["seed"])
    images = np.concatenate([x.numpy() for x, _ in ds])
    labels = np.array([s.label for s in subset])
    preds = model.predict(images, verbose=0).argmax(1)

    wrong = np.where(preds != labels)[0][: n // 2]
    right = np.where(preds == labels)[0][: n - len(wrong)]
    chosen = list(right) + list(wrong)

    cols = 6
    rows = int(np.ceil(len(chosen) / cols)) * 2
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 1.9))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    layer = GRADCAM_LAYER[model_name]
    for k, i in enumerate(chosen):
        r, c = (k // cols) * 2, k % cols
        cam, cls = gradcam_heatmap(model, images[i], layer)
        ok = preds[i] == labels[i]
        axes[r, c].imshow(images[i].squeeze(), cmap="gray")
        axes[r, c].set_title(f"true: {CLASS_NAMES[labels[i]]}", fontsize=8)
        axes[r + 1, c].imshow(overlay(images[i], cam))
        axes[r + 1, c].set_title(f"pred: {CLASS_NAMES[cls]}", fontsize=8,
                                 color="green" if ok else "red")
    fig.suptitle(f"Grad-CAM ({model_name}) - red titles are mistakes", fontsize=10)
    fig.tight_layout()
    path = out_dir / "gradcam.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    p.add_argument("--n", type=int, default=12, help="number of examples to show")
    add_config_args(p)
    args = p.parse_args(argv)
    print(run(args.model, load_config(args.config, args.overrides), args.n))


if __name__ == "__main__":
    main()
