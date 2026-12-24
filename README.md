# Driver Drowsiness Detection using Computer Vision and Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/novaivo/driver-drowsiness-detection/blob/main/notebooks/train_colab.ipynb)

Semester project for the **Artificial Neural Networks and Deep Learning** course, Department of AI, NUTECH.
Instructor: Syed Qasim Safeer Gardezi.

| Member | Registration No. |
|---|---|
| Aina Waseeq | F24607053 |
| Syed Mohiz | F24607035 |
| Muskan Fatima | F24607031 |
| Maryam Seher | F24607030 |

A real-time prototype that watches a driver through a webcam and warns them when they show signs of drowsiness.
A **CNN classifies each eye as open or closed**. Its output is combined with facial geometry and tracked over time, so a normal blink is ignored but a long eye closure, a rising PERCLOS or repeated yawning triggers escalating alerts.

<p align="center"><img src="docs/ui_preview.png" width="100%" alt="App interface: calibration, awake, wake-up alarm"></p>

> **Note:** This is a learning prototype, **not** a certified safety device. Long eye closure is only one possible sign of drowsiness.

---

## What makes this project different

The proposal asked for a CNN eye-state classifier with a webcam warning. This project does that and adds the following:

| Feature | Why it matters |
|---|---|
| **Two models compared:** a custom CNN and **MobileNetV2 transfer learning** | Compares accuracy against size and speed, using numbers from our own test set |
| **Subject-disjoint split** | No person appears in both train and test, so the accuracy is not inflated by identity leakage |
| **Grad-CAM explainability** | Heat-maps show whether the CNN looks at the eyelid/iris or at irrelevant pixels |
| **Per-condition evaluation** | Accuracy reported separately for glasses / lighting / reflections, using MRL metadata |
| **Hybrid decision: CNN + Eye Aspect Ratio** | The two signals have different failure modes, so the fused score is more stable than either one |
| **PERCLOS** | Standard fatigue measure from driver-safety research: % of time the eyes are closed over 60 s |
| **Yawn detection** (Mouth Aspect Ratio) | Catches early fatigue before the eyes start closing |
| **Personal calibration** (8 s) | Learns *your* normal eye opening, so glasses or narrow eyes do not cause false alarms |
| **Escalating alerts** | Warning chime → repeated beep → loud alarm with a flashing screen |
| **Session report** | After each drive: timeline graph, blinks/min, longest closure, alarm count |
| **TFLite export** | The CNN is 0.32 MB and takes about 4 ms per eye on a CPU (measured on Colab) |

---

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe FaceLandmarker<br/>478 landmarks]
    B --> C[Eye crops 64x64<br/>grayscale + CLAHE]
    B --> D[EAR<br/>eye aspect ratio]
    B --> E[MAR<br/>mouth aspect ratio]
    C --> F[CNN / MobileNetV2<br/>p closed]
    F --> G[Fused score<br/>0.7 CNN + 0.3 EAR]
    D --> G
    G --> H[Drowsiness monitor<br/>closure timer, PERCLOS, blinks]
    E --> I[Yawn counter]
    H --> J{Alert level}
    I --> J
    J --> K[Clean HUD + escalating sound]
    J --> L[Session report]
```

**Decision rules** (all thresholds are in `configs/default.yaml`):

| Level | Shown as | Triggered when |
|---|---|---|
| 0 | AWAKE | normal |
| 1 | WARNING | PERCLOS > 15 % over 60 s **or** ≥ 3 yawns in 5 min |
| 2 | DROWSY | eyes continuously closed > 1.5 s |
| 3 | WAKE UP! | DROWSY lasts another 3 s |

Blinks (< 1.5 s) are counted but never cause an alarm. The 1.5 s value is a **configurable project setting**, chosen by testing. It is not a medically validated threshold.

---

## Repository structure

```
driver-drowsiness-detection/
├── configs/default.yaml          # every setting in one place (seed, data, training, app thresholds)
├── notebooks/train_colab.ipynb   # one-click training on Google Colab (GPU)
├── scripts/
│   ├── download_mrl.py           # downloads + extracts the MRL Eye Dataset
│   └── make_synthetic_data.py    # tiny fake dataset used by the tests
├── src/drowsiness/
│   ├── config.py                 # YAML loading + --set overrides
│   ├── utils.py                  # seeding, logging, JSON
│   ├── data/dataset.py           # MRL parsing, subject-wise split, tf.data + augmentation
│   ├── models/architectures.py   # custom CNN and MobileNetV2
│   ├── models/export.py          # Keras -> TFLite
│   ├── training/train.py         # training entry point
│   ├── evaluation/evaluate.py    # metrics, confusion matrix, per-condition accuracy, latency
│   ├── evaluation/compare.py     # CNN vs MobileNetV2 table + chart
│   ├── evaluation/gradcam.py     # Grad-CAM heat-maps
│   ├── inference/landmarks.py    # MediaPipe landmarks, EAR, MAR, eye crops
│   ├── inference/eye_classifier.py # runs the .tflite / .keras model
│   ├── inference/monitor.py      # calibration, fusion, PERCLOS, yawns, alert levels
│   └── app/                      # main.py (loop), overlay.py (HUD), alerts.py, session.py
├── tests/                        # 20 pytest tests (logic, data, UI rendering, end-to-end)
├── models/                       # trained models go here
├── results/                      # graphs, metrics and session reports
├── CHANGELOG.md
└── requirements.txt
```

---

## Setup (Windows)

Requires **Python 3.10–3.12** (3.11 recommended) and a webcam.

```powershell
git clone https://github.com/novaivo/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On macOS/Linux, activate with `source .venv/bin/activate`. On first run the app downloads the 3.6 MB MediaPipe face model into `models/`.

---

## Dataset

**MRL Eye Dataset** (Fusek, 2018): 84,898 infrared eye images from 37 people. Each label is in the file name: subject, eye state, glasses, reflections, lighting and sensor.

```powershell
python scripts/download_mrl.py        # -> data/mrlEyes_2018_01/
```

If the official server is down, use the Kaggle mirror (`imadeddinedjerarda/mrl-eye-dataset`) and unzip it into `data/mrlEyes_2018_01/`. The loader also accepts `open/closed` or `awake/sleepy` folder layouts.

Preprocessing: grayscale, resize to 64×64, scale to [0, 1]. Training augmentation: horizontal flip, ±6 % rotation, zoom, brightness and contrast. Split: **70 / 15 / 15 by subject**, fixed seed 42. The exact file lists are saved in `results/<model>/split.json`.

---

## Training & evaluation

### Option A: Google Colab (recommended, free GPU)
Click the **Open in Colab** badge at the top (or open `notebooks/train_colab.ipynb` in Colab), set the runtime to **T4 GPU**, put your repo URL in the first code cell and choose **Run all**.
It trains both models, evaluates them, draws Grad-CAM, compares them and downloads `trained_outputs.zip`.
Unzip that file inside the repo folder on your laptop.

### Option B: local
```powershell
python -m drowsiness.training.train --model cnn
python -m drowsiness.evaluation.evaluate --model cnn
python -m drowsiness.evaluation.gradcam --model cnn
python -m drowsiness.training.train --model mobilenet
python -m drowsiness.evaluation.evaluate --model mobilenet
python -m drowsiness.evaluation.compare
```
For a faster CPU run, train on a subset: `--set data.max_per_subject=600`.

### Outputs

| File | Content |
|---|---|
| `results/<model>/curves.png` | training vs validation accuracy & loss |
| `results/<model>/confusion_matrix.png` | counts + percentages |
| `results/<model>/classification_report.txt` | precision / recall / F1 per class |
| `results/<model>/metrics.json` | all metrics + CPU latency + model size |
| `results/<model>/per_condition.csv` | accuracy with/without glasses, good/bad light, reflections |
| `results/<model>/gradcam.png` | Grad-CAM heat-maps (mistakes in red) |
| `results/comparison.md` / `.png` | CNN vs MobileNetV2 |

"Closed" is treated as the **positive class**, because missing a closed eye is the dangerous error. Recall (closed) is therefore the most important number.

---

## Run the webcam app

```powershell
python -m drowsiness.app.main                                   # uses models/cnn.tflite
python -m drowsiness.app.main --model models/mobilenet.tflite   # try the other model
python -m drowsiness.app.main --video my_test_clip.mp4          # recorded video instead of webcam
python -m drowsiness.app.main --camera 1 --no-sound
```

1. For the first **8 seconds**, look ahead with your eyes open and mouth closed (calibration).
2. Keys: **q** quit · **c** recalibrate · **d** show the eye crops sent to the CNN, plus EAR/MAR values.
3. When you quit, the session report is saved in `results/sessions/<date_time>/` (`timeline.png`, `summary.json`, `log.csv`).

Every threshold can be changed without editing code, for example:
`python -m drowsiness.app.main --set app.closed_seconds_alarm=2.0 --set app.cnn_weight=0.8`

---

## Results

Both models were trained on Google Colab (T4 GPU, TensorFlow 2.21) and evaluated on a **held-out, subject-disjoint test set of 10,076 images** from people the models never saw during training. "Closed" is the positive class.

| Model | Accuracy | Precision (closed) | Recall (closed) | F1 (closed) | ROC-AUC | Params | TFLite size | CPU latency* |
|---|---|---|---|---|---|---|---|---|
| **Custom CNN** | **98.63 %** | **98.06 %** | **99.17 %** | **98.61 %** | **0.9994** | 304,546 | 0.32 MB | 4.30 ms |
| MobileNetV2 (α = 0.35) | 94.09 % | 92.25 % | 96.01 % | 94.09 % | 0.9828 | 412,770 | 0.56 MB | 1.96 ms |

\*Single image, TFLite, Colab CPU. Training took about 36 minutes per model.

<p align="center"><img src="results/comparison.png" width="70%" alt="CNN vs MobileNetV2"></p>

### Accuracy by capture condition (test set)

| Condition | n | Custom CNN | MobileNetV2 |
|---|---|---|---|
| No glasses | 7,818 | 99.62 % | 98.57 % |
| Glasses | 2,258 | 95.22 % | 78.61 % |
| Bad lighting | 9,017 | 98.55 % | 93.62 % |
| Good lighting | 1,059 | 99.34 % | 98.11 % |
| No reflection | 8,807 | 98.99 % | 96.16 % |
| Small reflection | 898 | 99.00 % | 87.75 % |
| Big reflection | 371 | 89.22 % | 60.38 % |

### Key findings

1. **The small custom CNN beats MobileNetV2** by 4.5 points of accuracy, with 26 % fewer parameters. ImageNet features come from colour photos of objects, and they transfer poorly to small grayscale infrared eye crops. A purpose-built network learns the eyelid shape directly.
2. **Recall for closed eyes is 99.17 %.** For a safety system this matters most: fewer than 1 in 100 closed eyes are missed.
3. **No over-fitting.** Training and validation curves end close together (98.8 % vs 98.3 %). One validation spike at epoch 5 was recovered by the next epoch, and the learning-rate scheduler stabilised the rest of training.
4. **Glasses and strong reflections are the hardest cases.** Accuracy drops to 95.2 % with glasses and 89.2 % with big reflections. Grad-CAM shows why: on correct predictions the network focuses on the eyelid and iris, but on most mistakes its attention is drawn to bright glare spots on the lens.
5. **MobileNetV2 was still improving when training stopped.** In the curves its accuracy jumps once fine-tuning starts (epoch 14), so more fine-tuning epochs would probably narrow the gap.

| Custom CNN: training curves | Custom CNN: confusion matrix |
|---|---|
| <img src="results/cnn/curves.png" alt="CNN curves"> | <img src="results/cnn/confusion_matrix.png" alt="CNN confusion matrix"> |

<p align="center"><img src="results/cnn/gradcam.png" width="85%" alt="Grad-CAM for the custom CNN"><br><em>Grad-CAM (custom CNN): the top rows are correct predictions focused on the eyelid and iris; red titles are mistakes, mostly on glare from glasses.</em></p>

MobileNetV2 graphs: [curves](results/mobilenet/curves.png) · [confusion matrix](results/mobilenet/confusion_matrix.png) · [Grad-CAM](results/mobilenet/gradcam.png). The full numbers are in `results/<model>/metrics.json` and `classification_report.txt`.

The live app uses **`models/cnn.tflite`** by default, and both trained models are included in this repository, so the demo runs without retraining.

### System test checklist (from the proposal)

| Scenario | Expected behaviour | Observed |
|---|---|---|
| Normal blinking | counted as blinks, no alarm | |
| Eyes closed > 1.5 s | DROWSY + beep | |
| Eyes closed > 4.5 s | WAKE UP + loud alarm | |
| Repeated yawning | WARNING | |
| Dim lighting | still detects face / eyes | |
| Wearing glasses | no false alarms after calibration | |
| Face out of view | "Face not detected" message, no alarm | |
| Webcam unavailable | clear error message | |

---

## Tests & reproducibility

```powershell
pytest              # 20 tests: monitor logic, data split, features, UI rendering, end-to-end training
pytest -m "not slow"  # skip the training smoke test
```

- One config file and one global seed (`seed: 42`), with deterministic TF ops where supported.
- The exact train/val/test file lists are saved for every run.
- `history.csv`, `metrics.json` and `train_summary.json` (which records the TF version) are saved with every model.

---

## Limitations

- MRL images are **infrared**; webcams record visible light. Augmentation and CLAHE reduce this domain gap but do not remove it.
- Sunglasses, strong head turns or very dark cabins can hide the eyes.
- PERCLOS and yawn thresholds come from literature and testing, not from a clinical study.
- Drowsiness has other signs (head nodding, lane drift) that are not modelled here.

**Possible improvements:** temporal models (CNN + LSTM) over eye sequences, head-pose nodding detection, IR camera for night driving, deployment on a Raspberry Pi.

---

## References

1. Fusek, R. (2018). *Pupil localization using geodesic distance*. ISVC. (MRL Eye Dataset)
2. Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks*. CVWW.
3. Wierwille, W. et al. (1994). *Research on vehicle-based driver status/performance monitoring*. NHTSA. (PERCLOS)
4. Dinges, D., & Grace, R. (1998). *PERCLOS: A valid psychophysiological measure of alertness*. FHWA.
5. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
6. Selvaraju, R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*. ICCV.
7. Kartynnik, Y. et al. (2019). *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*. (MediaPipe Face Mesh)

The final project report is in [docs/Final_Project_Report.pdf](docs/Final_Project_Report.pdf).

See [CHANGELOG.md](CHANGELOG.md) for the version history. Licensed under MIT.
