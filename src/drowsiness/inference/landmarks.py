"""Face landmarks with MediaPipe FaceLandmarker (478 points).

From the landmarks we compute
* eye crops (64x64 grayscale, CLAHE-equalised) for the CNN,
* Eye Aspect Ratio (EAR)  - Soukupova & Cech, 2016,
* Mouth Aspect Ratio (MAR) - used for yawn detection.

MediaPipe is more robust than Haar cascades to glasses, head rotation and dim
light, and gives both eyes and the mouth from a single model.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# Landmark indices (MediaPipe face mesh). Order for EAR: p1..p6 as in the paper.
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MOUTH = {"left": 78, "right": 308, "pairs": [(81, 178), (13, 14), (311, 402)]}


def eye_aspect_ratio(pts: np.ndarray) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). ~0.25-0.35 open, < 0.15 closed."""
    p1, p2, p3, p4, p5, p6 = pts
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) /
                 (2.0 * np.linalg.norm(p1 - p4) + 1e-6))


def mouth_aspect_ratio(lm: np.ndarray) -> float:
    """Mean vertical lip opening divided by mouth width. Yawning gives > ~0.5."""
    width = np.linalg.norm(lm[MOUTH["left"]] - lm[MOUTH["right"]]) + 1e-6
    vertical = np.mean([np.linalg.norm(lm[a] - lm[b]) for a, b in MOUTH["pairs"]])
    return float(vertical / width)


def crop_eye(gray: np.ndarray, pts: np.ndarray, size: int = 64, margin: float = 0.45):
    """Square crop around the eye contour, resized to ``size`` and scaled to [0, 1].

    MRL images are tight, square eye crops; the margin reproduces that framing.
    Returns (crop, box) or (None, None) if the eye is outside the frame.
    """
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (0.5 + margin)
    h, w = gray.shape
    a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
    c, d = int(min(cx + half, w)), int(min(cy + half, h))
    if c - a < 8 or d - b < 8:
        return None, None
    crop = cv2.resize(gray[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA)
    crop = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(crop)
    return (crop.astype(np.float32) / 255.0)[..., None], (a, b, c, d)


@dataclass
class FaceResult:
    landmarks: np.ndarray            # (478, 2) pixel coordinates
    ear: float                       # mean EAR of both eyes
    mar: float
    eye_crops: list                  # list of (64, 64, 1) arrays
    eye_boxes: list                  # list of (x0, y0, x1, y1)


class FaceAnalyzer:
    """Run MediaPipe FaceLandmarker on video frames (VIDEO running mode)."""

    def __init__(self, model_dir: str | Path = "models", eye_size: int = 64):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.eye_size = eye_size
        task_path = Path(model_dir) / "face_landmarker.task"
        if not task_path.exists():  # one-time ~3.6 MB download
            task_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading MediaPipe face model to {task_path} ...")
            urllib.request.urlretrieve(MODEL_URL, task_path)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceResult | None:
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)  # must be strictly increasing
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        lm = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float32)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        crops, boxes = [], []
        for contour in (RIGHT_EYE_CONTOUR, LEFT_EYE_CONTOUR):
            crop, box = crop_eye(gray, lm[contour], self.eye_size)
            if crop is not None:
                crops.append(crop)
                boxes.append(box)
        ear = (eye_aspect_ratio(lm[RIGHT_EYE_EAR]) + eye_aspect_ratio(lm[LEFT_EYE_EAR])) / 2
        return FaceResult(lm, ear, mouth_aspect_ratio(lm), crops, boxes)

    def close(self) -> None:
        self.landmarker.close()
