# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]
### To do
- Run the system test checklist on the webcam app (lighting, glasses, blinking, no face) and record the observations in the README.

## [1.2.0] - 2026-12-25
### Added
- On-screen mouth gauge and "Yawning..." / "YAWN DETECTED" banner.
- Final project report (`docs/Final_Project_Report.docx` and `.pdf`).
- Test for yawn detection with signal jitter and a moderate mouth opening.

### Changed
- Redesigned the bottom metrics panel of the live view.
- Eye closure now also triggers on a clear EAR drop, with hysteresis so flicker does not reset the closure timer.
- Yawn detection uses a smoothed MAR, hysteresis and a 0.4 s grace period. Lowered `yawn_mar_min` to 0.35 and `yawn_min_seconds` to 0.8, and capped the yawn threshold at 0.6.

## [1.1.0] - 2026-12-12
### Added
- Trained models `models/cnn.tflite` and `models/mobilenet.tflite` (Colab, T4 GPU, TensorFlow 2.21).
- Full evaluation results: training curves, confusion matrices, classification reports, per-condition accuracy, Grad-CAM and the model comparison.
- README results section with key findings; `docs/report_results.md` written for the project report.
- "Open in Colab" badge in the README.

### Results
- Custom CNN: 98.63 % accuracy and 99.17 % recall on closed eyes (subject-disjoint test set, 10,076 images).
- MobileNetV2: 94.09 % accuracy.

### Fixed
- Colab notebook: sets `PYTHONPATH`, stops at the first failing step and streams training logs live.

## [1.0.0] - 2026-12-11
### Added
- **Real-time app** (`drowsiness.app.main`): webcam or video input, minimal HUD, keyboard controls (quit / recalibrate / details).
- **Escalating audio alerts** on a background thread: warning chime, repeated beep, loud alarm.
- **Session recorder**: `log.csv`, `summary.json` and `timeline.png` after every run.
- **Personal calibration** of the eye-opening, mouth and score baselines during the first 8 s.
- **PERCLOS** over a 60 s rolling window and **yawn detection** from the Mouth Aspect Ratio.
- **Hybrid eye-closure score** that fuses the CNN probability with the Eye Aspect Ratio.
- `pytest` suite with 19 tests, including an end-to-end training smoke test on synthetic data.
- Google Colab notebook to train, evaluate, compare and download all outputs in one run.

## [0.3.0] - 2026-12-11
### Added
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report.
- Per-condition accuracy (glasses / lighting / reflections) using MRL metadata.
- CPU latency and model-size benchmark (Keras vs TFLite).
- Grad-CAM visualisation for both models.
- CNN vs MobileNetV2 comparison table and chart.

## [0.2.0] - 2026-12-11
### Added
- Custom CNN (3 conv blocks, BatchNorm, global average pooling, ~0.30 M parameters).
- MobileNetV2 transfer-learning model with two-phase training (frozen head, then fine-tuning).
- Training script with early stopping, LR scheduling, class weights, history CSV and curve plots.
- TFLite export with dynamic-range quantisation.

### Changed
- BatchNorm momentum set to 0.9 so running statistics settle faster on small subsets.

## [0.1.0] - 2026-12-11
### Added
- Project structure, YAML configuration with CLI overrides, global seeding.
- MRL Eye Dataset parser (labels from file names, folder-label fallback for Kaggle copies).
- Subject-disjoint train/validation/test split and optional per-subject subsampling.
- `tf.data` pipeline with augmentation (flip, rotation, zoom, brightness, contrast).
- Dataset download script and synthetic data generator for tests.
