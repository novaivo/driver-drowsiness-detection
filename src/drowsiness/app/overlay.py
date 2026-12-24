"""Minimal, clean heads-up display drawn on the video with OpenCV.

Layout
    top-left   : status pill (AWAKE / WARNING / DROWSY / WAKE UP!)
    top-right  : key hints
    bottom     : one translucent strip with eye score bar, PERCLOS, yawns, blinks, FPS
    border     : thin coloured frame for warnings, thick flashing frame for alarms
    centre     : calibration card with progress bar (first few seconds only)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
# BGR colours
WHITE, MUTED, DARK = (245, 245, 245), (170, 170, 170), (24, 24, 24)
LEVEL_COLORS = {0: (120, 200, 80), 1: (40, 180, 250), 2: (60, 60, 235), 3: (40, 40, 255)}


def rounded_rect(img, p0, p1, color, radius=12, alpha=1.0):
    """Filled rectangle with rounded corners, optionally translucent."""
    overlay = img.copy() if alpha < 1 else img
    x0, y0 = p0
    x1, y1 = p1
    r = int(min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    cv2.rectangle(overlay, (x0 + r, y0), (x1 - r, y1), color, -1, AA)
    cv2.rectangle(overlay, (x0, y0 + r), (x1, y1 - r), color, -1, AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, AA)
    if alpha < 1:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


def text(img, s, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, AA)


def draw_status(img, state) -> None:
    color = LEVEL_COLORS[state.level]
    label = "CALIBRATING" if state.calibrating else state.level_name
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.62, 2)
    rounded_rect(img, (16, 16), (16 + tw + 52, 52), DARK, 18, alpha=0.75)
    cv2.circle(img, (36, 34), 7, MUTED if state.calibrating else color, -1, AA)
    text(img, label, (52, 41), 0.62, WHITE, 2)
    if state.reasons and not state.calibrating and state.level > 0:
        text(img, " | ".join(state.reasons), (18, 74), 0.5, color, 1)


def draw_hints(img) -> None:
    s = "Q quit   C recalibrate   D details"
    (tw, _), _ = cv2.getTextSize(s, FONT, 0.42, 1)
    text(img, s, (img.shape[1] - tw - 16, 36), 0.42, MUTED)


def _bar(img, x0, x1, y, frac, color, marker=None, h=8):
    """Rounded progress bar with an optional threshold tick."""
    cv2.line(img, (x0, y), (x1, y), (62, 62, 62), h, AA)
    if frac > 0:
        fx = int(x0 + (x1 - x0) * min(1.0, frac))
        cv2.line(img, (x0, y), (max(x0 + 1, fx), y), color, h, AA)
    if marker is not None:
        mx = int(x0 + (x1 - x0) * min(1.0, marker))
        cv2.line(img, (mx, y - h), (mx, y + h), WHITE, 2, AA)


def draw_metrics(img, state, fps: float) -> None:
    h, w = img.shape[:2]
    ph = 92
    y0 = h - ph - 14
    rounded_rect(img, (16, y0), (w - 16, h - 14), DARK, 16, alpha=0.78)

    # --- left: eye + mouth gauges --------------------------------------------
    bx0, bx1 = 36, 236
    eyes_col = LEVEL_COLORS[2] if state.eyes_closed else LEVEL_COLORS[0]
    text(img, "EYES", (bx0, y0 + 26), 0.42, MUTED)
    text(img, "CLOSED" if state.eyes_closed else "OPEN", (bx1 - 52, y0 + 26), 0.42, eyes_col, 1)
    score = 0.0 if np.isnan(state.score) else state.score
    _bar(img, bx0, bx1, y0 + 38, score, eyes_col, state.threshold)

    mouth_col = LEVEL_COLORS[1] if state.mouth_open else LEVEL_COLORS[0]
    text(img, "MOUTH", (bx0, y0 + 62), 0.42, MUTED)
    text(img, "YAWNING" if state.mouth_open else "CLOSED", (bx1 - 62, y0 + 62), 0.42, mouth_col, 1)
    ythr = max(state.yawn_threshold, 1e-3)
    _bar(img, bx0, bx1, y0 + 74, state.mar / (ythr * 1.6), mouth_col, 1 / 1.6)

    # --- right: stat columns ---------------------------------------------------
    items = [("PERCLOS", f"{state.perclos:.0%}", LEVEL_COLORS[1] if state.perclos > 0.15 else WHITE),
             ("YAWNS", str(state.yawns_recent), LEVEL_COLORS[1] if state.yawns_recent else WHITE),
             ("BLINKS", str(state.blinks), WHITE),
             ("CLOSED", f"{state.closed_for:.1f}s", LEVEL_COLORS[2] if state.closed_for > 0.5 else WHITE),
             ("FPS", f"{fps:.0f}", MUTED)]
    x = bx1 + 36
    step = max(78, (w - 40 - x) // len(items))
    for i, (label, val, col) in enumerate(items):
        if i:
            cv2.line(img, (x - 14, y0 + 18), (x - 14, y0 + ph - 18), (70, 70, 70), 1, AA)
        text(img, label, (x, y0 + 32), 0.42, MUTED)
        text(img, val, (x, y0 + 66), 0.85, col, 2)
        x += step


def draw_yawn_toast(img, state) -> None:
    """Small banner while a yawn is being timed / has just been counted."""
    if not state.mouth_open or state.calibrating:
        return
    h, w = img.shape[:2]
    label = "YAWN DETECTED" if state.yawn_progress >= 1.0 else "Yawning..."
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    cw = max(tw + 40, 190)
    x0, y0 = (w - cw) // 2, 16
    rounded_rect(img, (x0, y0), (x0 + cw, y0 + 54), DARK, 16, alpha=0.8)
    text(img, label, (x0 + (cw - tw) // 2, y0 + 26), 0.6, LEVEL_COLORS[1], 2)
    _bar(img, x0 + 20, x0 + cw - 20, y0 + 40, state.yawn_progress, LEVEL_COLORS[1], h=5)


def draw_border(img, level: int) -> None:
    if level == 0:
        return
    color = LEVEL_COLORS[level]
    if level == 3 and int(time.time() * 4) % 2:   # flash at 2 Hz
        return
    thickness = {1: 4, 2: 10, 3: 16}[level]
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, thickness)
    if level >= 2:
        msg = "WAKE UP!" if level == 3 else "EYES CLOSED"
        (tw, th), _ = cv2.getTextSize(msg, FONT, 1.4, 3)
        cx, cy = (img.shape[1] - tw) // 2, img.shape[0] // 2
        rounded_rect(img, (cx - 24, cy - th - 22), (cx + tw + 24, cy + 22), color, 16, alpha=0.85)
        text(img, msg, (cx, cy), 1.4, WHITE, 3)


def draw_calibration(img, progress: float) -> None:
    h, w = img.shape[:2]
    cw, ch = 380, 96
    x0, y0 = (w - cw) // 2, h - ch - 90
    rounded_rect(img, (x0, y0), (x0 + cw, y0 + ch), DARK, 16, alpha=0.8)
    text(img, "Calibrating", (x0 + 22, y0 + 32), 0.62, WHITE, 2)
    text(img, "Look at the road, eyes open, mouth closed", (x0 + 22, y0 + 56), 0.45, MUTED)
    cv2.line(img, (x0 + 22, y0 + 76), (x0 + cw - 22, y0 + 76), (70, 70, 70), 6, AA)
    cv2.line(img, (x0 + 22, y0 + 76), (int(x0 + 22 + (cw - 44) * progress), y0 + 76), WHITE, 6, AA)


def draw_details(img, face) -> None:
    """Debug view: eye crops used by the CNN and landmark boxes."""
    if face is None:
        return
    for (a, b, c, d) in face.eye_boxes:
        cv2.rectangle(img, (a, b), (c, d), (200, 200, 200), 1, AA)
    for i, crop in enumerate(face.eye_crops):
        thumb = cv2.cvtColor((crop.squeeze() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        thumb = cv2.resize(thumb, (72, 72), interpolation=cv2.INTER_NEAREST)
        y, x = 90, img.shape[1] - 16 - (i + 1) * 80
        img[y:y + 72, x:x + 72] = thumb
    text(img, f"EAR {face.ear:.2f}  MAR {face.mar:.2f}", (img.shape[1] - 176, 180), 0.42, MUTED)


def render(img, state, face, fps: float, details: bool) -> np.ndarray:
    draw_border(img, state.level)
    draw_status(img, state)
    draw_hints(img)
    draw_yawn_toast(img, state)
    if details:
        draw_details(img, face)
    if state.calibrating:
        draw_calibration(img, state.calibration_progress)
    else:
        draw_metrics(img, state, fps)
    if not state.face:
        text(img, "Face not detected - adjust camera or lighting", (18, 100), 0.5, LEVEL_COLORS[1])
    return img
