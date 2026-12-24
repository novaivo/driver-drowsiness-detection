"""Drowsiness state machine (pure Python, no camera or TF needed -> unit-testable).

Every frame we receive the CNN's closed-eye probability, the EAR and the MAR.
The monitor turns these noisy per-frame signals into a stable decision:

1. **Personal calibration** (first few seconds, eyes open, mouth closed):
   learns the user's normal EAR, MAR and score level, so people with glasses
   or naturally narrow eyes do not trigger false alarms.
2. **Fused eye-closure score** = w * CNN + (1 - w) * EAR-score.
3. **Continuous-closure timer** - a blink (~0.1-0.4 s) is ignored; closure
   longer than ``closed_seconds_alarm`` raises an ALARM, which escalates to a
   LOUD alarm if it continues.
4. **PERCLOS** - percentage of time the eyes were closed over a rolling window;
   a widely used fatigue measure (Wierwille et al., 1994; Dinges & Grace, 1998).
5. **Yawn counting** from the MAR.

Alert levels: 0 AWAKE, 1 WARNING (fatigue signs), 2 DROWSY (eyes closed too
long), 3 WAKE UP (alarm escalated).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

LEVEL_NAMES = {0: "AWAKE", 1: "WARNING", 2: "DROWSY", 3: "WAKE UP!"}


@dataclass
class MonitorState:
    t: float
    calibrating: bool
    calibration_progress: float      # 0..1
    face: bool
    score: float                     # fused closed-eye score 0..1 (nan if no face)
    threshold: float
    eyes_closed: bool
    closed_for: float                # seconds of current continuous closure
    perclos: float                   # 0..1
    mouth_open: bool
    yawns_recent: int
    blinks: int
    level: int
    reasons: list = field(default_factory=list)
    mar: float = 0.0                 # smoothed mouth aspect ratio
    yawn_threshold: float = 0.0
    yawn_progress: float = 0.0       # 0..1 while a yawn is being timed

    @property
    def level_name(self) -> str:
        return LEVEL_NAMES[self.level]


class DrowsinessMonitor:
    def __init__(self, cfg: dict):
        a = cfg["app"] if "app" in cfg else cfg
        self.cfg = a
        self.w = float(a["cnn_weight"])
        self.threshold = float(a["closed_prob_threshold"])
        self.ear_open = 0.28           # typical open-eye EAR until calibrated
        self.mar_closed = 0.05         # typical closed-mouth MAR until calibrated
        self.calib_seconds = float(a["calibration_seconds"])
        self.reset_calibration()
        self._closed_since: float | None = None
        self._mouth_since: float | None = None
        self._yawn_counted = False
        self._mouth_last_open: float | None = None
        self._mar_buf: deque = deque(maxlen=5)
        self._history: deque = deque()          # (t, closed) for PERCLOS
        self._yawns: deque = deque()            # yawn timestamps
        self._alarm_since: float | None = None
        self.blinks = 0
        self.longest_closure = 0.0

    # ------------------------------------------------------------------ calibration
    def reset_calibration(self) -> None:
        self._calib: list[tuple[float, float, float]] = []
        self._calib_start: float | None = None
        self.calibrated = self.calib_seconds <= 0

    def _finish_calibration(self) -> None:
        data = np.array(self._calib)
        if len(data) >= 5:
            p, ear, mar = data[:, 0], data[:, 1], data[:, 2]
            self.ear_open = float(np.median(ear))
            self.mar_closed = float(np.clip(np.median(mar), 0.0, 0.15))   # ignore talking during calibration
            fused = self.fuse(p, ear)
            # Threshold sits well above the user's own open-eye score
            self.threshold = float(np.clip(np.mean(fused) + 3 * np.std(fused) + 0.15, 0.45, 0.85))
        self.calibrated = True

    # ------------------------------------------------------------------ signals
    def ear_score(self, ear):
        """0 when EAR is at the user's open level, 1 when it dropped by half or more."""
        return np.clip((self.ear_open - np.asarray(ear)) / (0.5 * self.ear_open), 0.0, 1.0)

    def fuse(self, p_closed, ear):
        return self.w * np.asarray(p_closed) + (1 - self.w) * self.ear_score(ear)

    def yawn_threshold(self) -> float:
        thr = max(float(self.cfg.get("yawn_mar_min", 0.35)), self.mar_closed * float(self.cfg["yawn_mar_ratio"]))
        return min(thr, 0.6)

    # ------------------------------------------------------------------ main update
    def update(self, t: float, p_closed: float | None, ear: float | None, mar: float | None) -> MonitorState:
        """Feed one frame. Pass ``None`` values when no face was detected."""
        face = p_closed is not None and not math.isnan(p_closed)

        # ---- calibration phase ------------------------------------------------
        if not self.calibrated:
            if self._calib_start is None:
                self._calib_start = t
            if face:
                self._calib.append((p_closed, ear, mar))
            progress = min(1.0, (t - self._calib_start) / self.calib_seconds)
            if progress >= 1.0:
                self._finish_calibration()
            return MonitorState(t, not self.calibrated, progress, face, float("nan"), self.threshold,
                                False, 0.0, 0.0, False, 0, self.blinks, 0, ["calibrating"])

        # ---- eye closure -------------------------------------------------------
        score = float(self.fuse(p_closed, ear)) if face else float("nan")
        # Closed if the fused score is high, OR the EAR alone shows a clear drop from the user's
        # open level (covers webcams/angles where the CNN is unsure). Hysteresis: once closed,
        # the eye must reopen clearly before the closure timer resets, so flicker cannot hide it.
        ear_drop = float(self.ear_score(ear)) if face and ear is not None else 0.0
        enter = face and (score >= self.threshold or ear_drop >= 0.6)
        stay = face and (score >= 0.75 * self.threshold or ear_drop >= 0.4)
        closed = bool(stay if self._closed_since is not None else enter)
        if closed:
            if self._closed_since is None:
                self._closed_since = t
        else:
            if self._closed_since is not None:
                dur = t - self._closed_since
                self.longest_closure = max(self.longest_closure, dur)
                if dur < float(self.cfg["closed_seconds_alarm"]):
                    self.blinks += 1
            self._closed_since = None
        closed_for = t - self._closed_since if self._closed_since is not None else 0.0

        # ---- PERCLOS (only frames with a face count) ---------------------------
        window = float(self.cfg["perclos_window_seconds"])
        if face:
            self._history.append((t, closed))
        while self._history and self._history[0][0] < t - window:
            self._history.popleft()
        perclos = float(np.mean([c for _, c in self._history])) if self._history else 0.0
        history_span = (self._history[-1][0] - self._history[0][0]) if len(self._history) > 1 else 0.0

        # ---- yawns -----------------------------------------------------------
        # MAR is smoothed (median of the last few frames) and uses hysteresis plus a short
        # grace period, so landmark jitter or a brief tracking loss does not cancel a yawn.
        if face and mar is not None and not math.isnan(mar):
            self._mar_buf.append(float(mar))
        elif not face:
            self._mar_buf.clear()
        mar_s = float(np.median(self._mar_buf)) if self._mar_buf else 0.0
        thr = self.yawn_threshold()
        if self._mouth_since is None:
            raw_open = face and mar_s >= thr
        else:                                   # already open: stay open until clearly closed
            raw_open = face and mar_s >= thr * 0.75
        if raw_open:
            self._mouth_last_open = t
        in_grace = (self._mouth_since is not None and self._mouth_last_open is not None
                    and t - self._mouth_last_open <= float(self.cfg.get("yawn_grace_seconds", 0.4)))
        mouth_open = bool(raw_open or in_grace)
        yawn_progress = 0.0
        if mouth_open:
            if self._mouth_since is None:
                self._mouth_since, self._yawn_counted = t, False
            need = float(self.cfg["yawn_min_seconds"])
            yawn_progress = 1.0 if self._yawn_counted else min(1.0, (t - self._mouth_since) / need)
            if not self._yawn_counted and t - self._mouth_since >= need:
                self._yawns.append(t)
                self._yawn_counted = True
        else:
            self._mouth_since = None
        while self._yawns and self._yawns[0] < t - float(self.cfg["yawn_window_seconds"]):
            self._yawns.popleft()

        # ---- decide alert level ------------------------------------------------
        level, reasons = 0, []
        if perclos > float(self.cfg["perclos_warning"]) and history_span >= min(10.0, window):
            level, reasons = 1, reasons + [f"PERCLOS {perclos:.0%}"]
        if len(self._yawns) >= int(self.cfg["yawn_warning_count"]):
            level, reasons = 1, reasons + [f"{len(self._yawns)} yawns"]
        if closed_for >= float(self.cfg["closed_seconds_alarm"]):
            if self._alarm_since is None:
                self._alarm_since = t
            level = 2
            reasons.append(f"eyes closed {closed_for:.1f}s")
            if t - self._alarm_since >= float(self.cfg["escalate_after_seconds"]):
                level = 3
        else:
            self._alarm_since = None
        if not face:
            reasons.append("no face")

        return MonitorState(t, False, 1.0, face, score, self.threshold, closed, closed_for, perclos,
                            bool(mouth_open), len(self._yawns), self.blinks, level, reasons,
                            mar=mar_s, yawn_threshold=thr, yawn_progress=yawn_progress)
