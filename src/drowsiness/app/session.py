"""Session recorder: logs signals during a drive and writes a report at the end.

Each session gets a folder ``results/sessions/<date_time>/`` containing
    log.csv        ~10 rows per second: time, score, threshold, PERCLOS, MAR, level
    summary.json   duration, blinks, yawns, longest closure, time in each level
    timeline.png   eye-closure score, PERCLOS and alert levels over time
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..inference.monitor import LEVEL_NAMES
from ..utils import save_json

LEVEL_HEX = {1: "#f5a623", 2: "#e53e3e", 3: "#9b1c1c"}   # warning, drowsy, wake up


class SessionRecorder:
    def __init__(self, log_dir: str | Path, rate_hz: float = 10.0):
        self.dir = Path(log_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self._period = 1.0 / rate_hz
        self._last = -1e9
        self.alarm_events = 0
        self._prev_level = 0

    def log(self, state, mar: float | None) -> None:
        if state.calibrating:
            return
        if state.level >= 2 and self._prev_level < 2:
            self.alarm_events += 1
        self._prev_level = state.level
        if state.t - self._last < self._period:
            return
        self._last = state.t
        self.rows.append({"t": round(state.t, 3), "score": state.score, "threshold": state.threshold,
                          "closed": int(state.eyes_closed), "perclos": state.perclos,
                          "mar": mar if mar is not None else float("nan"),
                          "yawns_recent": state.yawns_recent, "level": state.level})

    def finish(self, monitor) -> Path | None:
        if len(self.rows) < 2:
            return None
        with open(self.dir / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

        t = np.array([r["t"] for r in self.rows])
        t = t - t[0]
        levels = np.array([r["level"] for r in self.rows])
        dt = np.diff(t, append=t[-1])
        summary = {
            "duration_minutes": round(float(t[-1]) / 60, 2),
            "blinks": monitor.blinks,
            "blinks_per_minute": round(monitor.blinks / max(t[-1] / 60, 1e-6), 1),
            "longest_eye_closure_s": round(monitor.longest_closure, 2),
            "alarm_events": self.alarm_events,
            "mean_perclos": round(float(np.nanmean([r["perclos"] for r in self.rows])), 3),
            "personal_threshold": round(monitor.threshold, 3),
            "time_in_level_s": {LEVEL_NAMES[k]: round(float(dt[levels == k].sum()), 1) for k in LEVEL_NAMES},
        }
        save_json(summary, self.dir / "summary.json")
        self._plot(t, levels)
        return self.dir

    def _plot(self, t, levels) -> None:
        score = np.array([r["score"] for r in self.rows], dtype=float)
        thr = np.array([r["threshold"] for r in self.rows], dtype=float)
        perclos = np.array([r["perclos"] for r in self.rows], dtype=float)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2]})
        for k in (1, 2, 3):  # shade alert periods
            mask = levels == k
            if mask.any():
                a1.fill_between(t, 0, 1, where=mask, color=LEVEL_HEX[k], alpha=0.18, step="post",
                                label=LEVEL_NAMES[k], linewidth=0)
        a1.plot(t, score, color="#333333", linewidth=1, label="eye-closure score")
        a1.plot(t, thr, color="#888888", linestyle="--", linewidth=1, label="personal threshold")
        a1.set_ylim(0, 1)
        a1.set_ylabel("score")
        a1.legend(loc="upper right", fontsize=8, ncol=5, frameon=False)
        a2.plot(t, perclos * 100, color="#2b6cb0", linewidth=1.5)
        a2.set_ylabel("PERCLOS %")
        a2.set_xlabel("time (s)")
        for ax in (a1, a2):
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        a1.set_title("Session timeline")
        fig.tight_layout()
        fig.savefig(self.dir / "timeline.png", dpi=150)
        plt.close(fig)
