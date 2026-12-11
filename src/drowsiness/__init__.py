"""Driver Drowsiness Detection using Computer Vision and Deep Learning.

Package layout
--------------
config      - load YAML settings + CLI overrides
utils       - seeding, logging, small helpers
data        - MRL Eye Dataset parsing, subject-wise splits, tf.data pipelines
models      - custom CNN and MobileNetV2 transfer-learning model
training    - training entry point (``python -m drowsiness.training.train``)
evaluation  - metrics, per-condition breakdown, model comparison, Grad-CAM
inference   - face landmarks, eye classifier, drowsiness state machine
app         - real-time webcam application (``python -m drowsiness.app.main``)
"""

__version__ = "1.0.0"
