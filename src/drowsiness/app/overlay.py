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
    s = "q quit   c recalibrate   d details"
    (tw, _), _ = cv2.getTextSize(s, FONT, 0.42, 1)
    text(img, s, (img.shape[1] - tw - 16, 36), 0.42, MUTED)


def draw_metrics(img, state, fps: float) -> None:
    h, w = img.shape[:2]
    y0 = h - 58
    rounded_rect(img, (16, y0), (w - 16, h - 14), DARK, 14, alpha=0.7)
    # eye-closure score bar with the personal threshold marker
    bx0, bx1, by = 34, 34 + 180, y0 + 30
    text(img, "EYES " + ("CLOSED" if state.eyes_closed else "OPEN"), (bx0, y0 + 20), 0.42, MUTED)
    cv2.line(img, (bx0, by), (bx1, by), (70, 70, 70), 6, AA)
    if not np.isnan(state.score):
        fill = int(bx0 + (bx1 - bx0) * min(1.0, state.score))
        cv2.line(img, (bx0, by), (max(bx0 + 1, fill), by), LEVEL_COLORS[2 if state.eyes_closed else 0], 6, AA)
    tx = int(bx0 + (bx1 - bx0) * state.threshold)
    cv2.line(img, (tx, by - 7), (tx, by + 7), WHITE, 2, AA)

    items = [("PERCLOS", f"{state.perclos:.0%}"), ("YAWNS", str(state.yawns_recent)),
             ("BLINKS", str(state.blinks)), ("CLOSED", f"{state.closed_for:.1f}s"), ("FPS", f"{fps:.0f}")]
    x = bx1 + 40
    step = max(80, (w - 32 - x) // len(items))
    for label, val in items:
        text(img, label, (x, y0 + 20), 0.42, MUTED)
        text(img, val, (x, y0 + 40), 0.58, WHITE, 1)
        x += step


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
    if details:
        draw_details(img, face)
    if state.calibrating:
        draw_calibration(img, state.calibration_progress)
    else:
        draw_metrics(img, state, fps)
    if not state.face:
        text(img, "Face not detected - adjust camera or lighting", (18, 100), 0.5, LEVEL_COLORS[1])
    return img
