"""Compare the custom CNN with MobileNetV2 (run after evaluating both).

Usage::

    python -m drowsiness.evaluation.compare

Writes ``results/comparison.md`` (a table ready to paste into the report) and
``results/comparison.png`` (accuracy / F1 vs model size and latency).
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import add_config_args, load_config, resolve
from ..utils import get_logger

log = get_logger()
COLUMNS = [
    ("accuracy", "Accuracy", "{:.2%}"),
    ("precision_closed", "Precision (closed)", "{:.2%}"),
    ("recall_closed", "Recall (closed)", "{:.2%}"),
    ("f1_closed", "F1 (closed)", "{:.2%}"),
    ("roc_auc", "ROC-AUC", "{:.4f}"),
    ("params", "Parameters", "{:,}"),
    ("tflite_size_mb", "TFLite size (MB)", "{:.2f}"),
    ("tflite_ms", "CPU latency (ms/img)", "{:.2f}"),
]


def fmt(value, pattern):
    return "-" if value is None else pattern.format(value)


def compare(cfg: dict) -> str:
    res = resolve(cfg["paths"]["results_dir"])
    rows = {}
    for name in ("cnn", "mobilenet"):
        path = res / name / "metrics.json"
        if path.exists():
            rows[name] = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        raise FileNotFoundError("No metrics found - run the evaluate step first.")

    header = "| Model | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---|" + "---|" * len(COLUMNS)
    lines = [header, sep]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt(m.get(k), p) for k, _, p in COLUMNS) + " |")
    table = "\n".join(lines)
    (res / "comparison.md").write_text("# Model comparison (test set)\n\n" + table + "\n", encoding="utf-8")

    # Bar chart: quality metrics side by side
    keys = ["accuracy", "precision_closed", "recall_closed", "f1_closed"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.8 / len(rows)
    for i, (name, m) in enumerate(rows.items()):
        xs = [k + i * width for k in range(len(keys))]
        bars = ax.bar(xs, [m[k] for k in keys], width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks([k + width * (len(rows) - 1) / 2 for k in range(len(keys))],
                  ["Accuracy", "Precision\n(closed)", "Recall\n(closed)", "F1\n(closed)"])
    lo = min(m[k] for m in rows.values() for k in keys)
    ax.set_ylim(max(0, lo - 0.1), 1.0)
    ax.legend()
    ax.set_title("Custom CNN vs MobileNetV2")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "comparison.png", dpi=150)
    plt.close(fig)
    log.info("\n%s", table)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    args = p.parse_args(argv)
    compare(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
