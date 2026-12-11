"""Overlay/session tests and a slow end-to-end training smoke test."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from drowsiness.app.overlay import render
from drowsiness.app.session import SessionRecorder
from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.inference.monitor import DrowsinessMonitor


def simulate(cfg, frames):
    mon = DrowsinessMonitor(cfg)
    states = []
    for i, (p, ear) in enumerate(frames):
        states.append(mon.update(i / 30, p, ear, 0.05))
    return mon, states


def test_overlay_renders_every_level():
    cfg = load_config()
    cfg["app"]["calibration_seconds"] = 1
    frames = [(0.05, 0.3)] * 40 + [(0.95, 0.05)] * 200
    _, states = simulate(cfg, frames)
    seen = set()
    for st in states:
        img = np.zeros((540, 960, 3), np.uint8)
        out = render(img, st, None, 30.0, details=False)
        assert out.shape == (540, 960, 3)
        seen.add(st.level)
    assert {0, 2, 3} <= seen


def test_session_report(tmp_path):
    cfg = load_config()
    cfg["app"]["calibration_seconds"] = 1
    mon = DrowsinessMonitor(cfg)
    rec = SessionRecorder(tmp_path)
    for i in range(30 * 8):
        closed = 120 <= i < 200
        st = mon.update(i / 30, 0.9 if closed else 0.05, 0.08 if closed else 0.3, 0.05)
        rec.log(st, 0.05)
    out = rec.finish(mon)
    assert (out / "summary.json").exists() and (out / "timeline.png").exists()
    assert rec.alarm_events == 1


@pytest.mark.slow
def test_end_to_end_training(tmp_path):
    pytest.importorskip("tensorflow")
    data = tmp_path / "synth"
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "make_synthetic_data.py"),
                    "--out", str(data), "--subjects", "6", "--per-class", "16"], check=True)
    sets = ["--set", f"data.root={data}", "--set", "train.epochs=1", "--set", "data.batch_size=16",
            "--set", f"paths.models_dir={tmp_path / 'models'}", "--set", f"paths.results_dir={tmp_path / 'results'}"]
    for module in ("drowsiness.training.train", "drowsiness.evaluation.evaluate"):
        subprocess.run([sys.executable, "-m", module, "--model", "cnn", *sets], check=True)
    from drowsiness.inference.eye_classifier import EyeClassifier

    clf = EyeClassifier(tmp_path / "models" / "cnn.tflite")
    probs = clf.predict_batch(np.random.rand(2, 64, 64, 1))
    assert probs.shape == (2, 2) and np.allclose(probs.sum(1), 1, atol=1e-3)
    assert (tmp_path / "results" / "cnn" / "confusion_matrix.png").exists()
