# models/

Trained models are saved here by `python -m drowsiness.training.train`, or unzipped here from the Colab `trained_outputs.zip`.

| File | Used by |
|---|---|
| `cnn.tflite`, `mobilenet.tflite` | the webcam app (small and fast; committed to git) |
| `cnn.keras`, `mobilenet.keras` | evaluation and Grad-CAM (not committed: too large) |
| `face_landmarker.task` | MediaPipe face model, downloaded automatically on the first app run |
