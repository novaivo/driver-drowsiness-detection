"""Evaluate a trained model on the held-out (subject-disjoint) test set.

Usage::

    python -m drowsiness.evaluation.evaluate --model cnn
    python -m drowsiness.evaluation.evaluate --model mobilenet

Outputs in ``results/<model>/``
    metrics.json                accuracy, precision, recall, F1, ROC-AUC, latency
    classification_report.txt   per-class precision / recall / F1
    confusion_matrix.png        counts + row-normalised percentages
    per_condition.csv           accuracy split by glasses / lighting / reflections
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from ..config import add_config_args, load_config, resolve
from ..data.dataset import CLASS_NAMES, Sample, make_dataset, parse_mrl_name
from ..utils import get_logger, save_json, set_seed

log = get_logger()
CONDITIONS = {
    "glasses": {0: "no glasses", 1: "glasses"},
    "lighting": {0: "bad light", 1: "good light"},
    "reflections": {0: "no reflection", 1: "small reflection", 2: "big reflection"},
}


def load_test_samples(out_dir: Path) -> list[Sample]:
    """Rebuild the exact test split saved during training."""
    with open(out_dir / "split.json", encoding="utf-8") as f:
        paths = json.load(f)["test"]
    samples = []
    for p in paths:
        s = parse_mrl_name(Path(p))
        if s is None:  # folder-labelled dataset
            from ..data.dataset import label_from_folders

            s = Sample(p, label_from_folders(Path(p)), "unknown")
        samples.append(s)
    return samples


def plot_confusion(cm: np.ndarray, out_path: Path, title: str) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=11)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def per_condition(samples: list[Sample], y_true, y_pred) -> list[dict]:
    """Accuracy for each MRL capture condition (empty if metadata unavailable)."""
    rows = []
    correct = np.asarray(y_true) == np.asarray(y_pred)
    for key, names in CONDITIONS.items():
        vals = np.array([s.meta.get(key, -1) for s in samples])
        for v, label in names.items():
            mask = vals == v
            if mask.sum():
                rows.append({"condition": key, "value": label, "n": int(mask.sum()),
                             "accuracy": float(correct[mask].mean())})
    return rows


def benchmark_latency(model_path: Path, img_size: int, runs: int = 200) -> dict:
    """Average single-image CPU latency for the Keras and TFLite versions."""
    from ..inference.eye_classifier import EyeClassifier

    out = {}
    x = np.random.rand(1, img_size, img_size, 1).astype("float32")
    for p in (model_path.with_suffix(".tflite"), model_path):
        if not p.exists():
            continue
        clf = EyeClassifier(p)
        clf.predict_batch(x)  # warm-up
        t0 = time.perf_counter()
        for _ in range(runs):
            clf.predict_batch(x)
        out[f"{p.suffix[1:]}_ms"] = round((time.perf_counter() - t0) / runs * 1000, 3)
        out[f"{p.suffix[1:]}_size_mb"] = round(p.stat().st_size / 1e6, 3)
    return out


def evaluate(model_name: str, cfg: dict) -> dict:
    import tensorflow as tf

    set_seed(cfg["seed"])
    out_dir = resolve(cfg["paths"]["results_dir"]) / model_name
    model_path = resolve(cfg["paths"]["models_dir"]) / f"{model_name}.keras"
    model = tf.keras.models.load_model(model_path)
    samples = load_test_samples(out_dir)
    ds = make_dataset(samples, cfg["data"]["img_size"], cfg["data"]["batch_size"], False, False, cfg["seed"])

    probs = model.predict(ds, verbose=0)
    y_true = np.array([s.label for s in samples])
    y_pred = probs.argmax(axis=1)
    # "closed" is the class that matters for safety, so it is the positive class
    pos = 0
    metrics = {
        "model": model_name,
        "n_test": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_closed": precision_score(y_true, y_pred, pos_label=pos, zero_division=0),
        "recall_closed": recall_score(y_true, y_pred, pos_label=pos, zero_division=0),
        "f1_closed": f1_score(y_true, y_pred, pos_label=pos, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "params": int(model.count_params()),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true == pos, probs[:, pos])
    except ValueError:
        metrics["roc_auc"] = None
    metrics.update(benchmark_latency(model_path, cfg["data"]["img_size"]))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_confusion(cm, out_dir / "confusion_matrix.png", f"{model_name} - test set")
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
                                   digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    rows = per_condition(samples, y_true, y_pred)
    if rows:
        with open(out_dir / "per_condition.csv", "w", encoding="utf-8") as f:
            f.write("condition,value,n,accuracy\n")
            for r in rows:
                f.write(f"{r['condition']},{r['value']},{r['n']},{r['accuracy']:.4f}\n")
    metrics["per_condition"] = rows
    np.save(out_dir / "test_probs.npy", probs)
    save_json(metrics, out_dir / "metrics.json")
    log.info("\n%s", report)
    log.info("Metrics: %s", {k: v for k, v in metrics.items() if k != "per_condition"})
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    add_config_args(p)
    args = p.parse_args(argv)
    evaluate(args.model, load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
