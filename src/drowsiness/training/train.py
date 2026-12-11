"""Train an eye-state classifier.

Usage::

    python -m drowsiness.training.train --model cnn
    python -m drowsiness.training.train --model mobilenet
    python -m drowsiness.training.train --model cnn --set train.epochs=3   # quick run

Outputs
    models/<name>.keras            best weights (lowest validation loss)
    models/<name>.tflite           quantised model for the webcam app
    results/<name>/history.csv     per-epoch accuracy / loss
    results/<name>/curves.png      training vs validation curves
    results/<name>/split.json      exact files in each split (reproducibility)
"""
from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from ..config import add_config_args, load_config, resolve
from ..data.dataset import class_weights, load_splits, make_dataset
from ..models.architectures import build_model
from ..models.export import export_tflite
from ..utils import get_logger, save_json, set_seed

log = get_logger()


def compile_model(model, lr: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def plot_curves(history: dict, out_path) -> None:
    """Accuracy and loss for train vs validation, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = range(1, len(history["loss"]) + 1)
    for ax, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(epochs, history[key], label="train", linewidth=2)
        ax.plot(epochs, history[f"val_{key}"], label="validation", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def merge_histories(*hists) -> dict:
    merged: dict = {}
    for h in hists:
        if h is None:
            continue
        for k, v in h.history.items():
            merged.setdefault(k, []).extend(v)
    return merged


def train(model_name: str, cfg: dict) -> dict:
    set_seed(cfg["seed"])
    t0 = time.time()
    models_dir = resolve(cfg["paths"]["models_dir"])
    out_dir = resolve(cfg["paths"]["results_dir"]) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------
    train_s, val_s, test_s, mode = load_splits(cfg, log)
    save_json({"mode": mode,
               "train": [s.path for s in train_s],
               "val": [s.path for s in val_s],
               "test": [s.path for s in test_s]}, out_dir / "split.json")
    d, t = cfg["data"], cfg["train"]
    train_ds = make_dataset(train_s, d["img_size"], d["batch_size"], True, t["augment"], cfg["seed"])
    val_ds = make_dataset(val_s, d["img_size"], d["batch_size"], False, False, cfg["seed"])
    cw = class_weights(train_s) if t["use_class_weights"] else None
    log.info("Class weights: %s", cw)

    # ---- model -----------------------------------------------------------
    model, base = build_model(model_name, cfg, pretrained=True)
    if base is not None:
        base.trainable = False               # phase 1: train only the new head
    compile_model(model, t["learning_rate"])
    model.summary(print_fn=lambda s: log.info(s))

    ckpt = models_dir / f"{model_name}.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["early_stopping_patience"],
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=t["epochs"],
                   class_weight=cw, callbacks=callbacks, verbose=2)

    # ---- phase 2 (MobileNetV2 only): fine-tune the top of the backbone ----
    h2 = None
    if base is not None and t.get("fine_tune_epochs", 0) > 0:
        base.trainable = True
        n_train = cfg["models"]["mobilenet"]["trainable_top_layers"]
        for layer in base.layers[:-n_train]:
            layer.trainable = False
        for layer in base.layers:            # keep BatchNorm statistics frozen
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        compile_model(model, t["fine_tune_lr"])
        log.info("Fine-tuning top %d backbone layers", n_train)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=t["fine_tune_epochs"],
                       class_weight=cw, callbacks=callbacks, verbose=2)

    # ---- save artefacts --------------------------------------------------
    model.save(ckpt)                         # best weights were restored by EarlyStopping
    hist = merge_histories(h1, h2)
    with open(out_dir / "history.csv", "w", encoding="utf-8") as f:
        keys = list(hist)
        f.write("epoch," + ",".join(keys) + "\n")
        for i in range(len(hist[keys[0]])):
            f.write(f"{i + 1}," + ",".join(f"{hist[k][i]:.5f}" for k in keys) + "\n")
    plot_curves(hist, out_dir / "curves.png")
    tfl = export_tflite(model, models_dir / f"{model_name}.tflite")

    summary = {"model": model_name, "params": int(model.count_params()),
               "epochs_run": len(hist["loss"]), "best_val_loss": float(min(hist["val_loss"])),
               "best_val_accuracy": float(max(hist["val_accuracy"])),
               "train_minutes": round((time.time() - t0) / 60, 2),
               "keras_path": str(ckpt), "tflite_path": str(tfl), "split_mode": mode,
               "tensorflow": tf.__version__}
    save_json(summary, out_dir / "train_summary.json")
    log.info("Done: %s", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    add_config_args(p)
    args = p.parse_args(argv)
    train(args.model, load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
