"""Real-time driver drowsiness monitor (webcam or video file).

Usage::

    python -m drowsiness.app.main                       # default webcam + models/cnn.tflite
    python -m drowsiness.app.main --model models/mobilenet.tflite
    python -m drowsiness.app.main --video test_clip.mp4 # run on a recorded video
    python -m drowsiness.app.main --no-sound

Keys:  q / Esc quit,  c recalibrate,  d show eye crops and EAR/MAR values
"""
from __future__ import annotations

import argparse
import time

import cv2

from ..config import add_config_args, load_config, resolve
from ..inference.eye_classifier import EyeClassifier
from ..inference.landmarks import FaceAnalyzer
from ..inference.monitor import DrowsinessMonitor
from .alerts import AlertPlayer
from .overlay import render
from .session import SessionRecorder

WINDOW = "Driver Drowsiness Monitor"


def open_source(video: str | None, camera_index: int) -> cv2.VideoCapture:
    if video:
        cap = cv2.VideoCapture(video)
    else:  # CAP_DSHOW opens webcams much faster on Windows
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else None
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Check --camera index or the file path, "
                         "and that no other app (Zoom, Teams) is using the webcam.")
    return cap


def run(cfg: dict, model_path: str, video: str | None, sound: bool, headless: bool = False,
        max_frames: int | None = None) -> str | None:
    a = cfg["app"]
    classifier = EyeClassifier(resolve(model_path))
    analyzer = FaceAnalyzer(resolve(cfg["paths"]["models_dir"]), classifier.img_size)
    monitor = DrowsinessMonitor(cfg)
    alerts = AlertPlayer(enabled=sound and not headless)
    recorder = SessionRecorder(resolve(a["log_dir"]))
    cap = open_source(video, int(a["camera_index"]))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

    details, fps, frames = False, 0.0, 0
    t_start, t_prev = time.perf_counter(), time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            if not video:
                frame = cv2.flip(frame, 1)                 # mirror view feels natural
            scale = a["frame_width"] / frame.shape[1]
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            # video files use their own clock so results do not depend on CPU speed
            t = frames / fps_video if video else time.perf_counter() - t_start
            face = analyzer.process(frame, int(t * 1000))
            if face is not None and face.eye_crops:
                state = monitor.update(t, classifier.p_closed(face.eye_crops), face.ear, face.mar)
            else:
                state = monitor.update(t, None, None, None)
            alerts.set_level(state.level)
            recorder.log(state, face.mar if face else None)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            if not headless:
                cv2.imshow(WINDOW, render(frame, state, face, fps, details))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    monitor.reset_calibration()
                if key == ord("d"):
                    details = not details
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if max_frames and frames >= max_frames:
                break
    finally:
        cap.release()
        alerts.close()
        analyzer.close()
        if not headless:
            cv2.destroyAllWindows()
    out = recorder.finish(monitor)
    if out:
        print(f"Session report saved to: {out}")
    return str(out) if out else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="path to .tflite or .keras (default from config)")
    p.add_argument("--video", default=None, help="video file instead of the webcam")
    p.add_argument("--camera", type=int, default=None, help="webcam index (default from config)")
    p.add_argument("--no-sound", action="store_true")
    p.add_argument("--headless", action="store_true", help="no window (for testing on servers)")
    add_config_args(p)
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.camera is not None:
        cfg["app"]["camera_index"] = args.camera
    run(cfg, args.model or cfg["app"]["model_path"], args.video,
        sound=cfg["app"]["sound"] and not args.no_sound, headless=args.headless)


if __name__ == "__main__":
    main()
