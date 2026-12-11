"""MRL Eye Dataset loading, subject-wise splitting and tf.data pipelines.

MRL file names encode their labels, e.g. ``s0001_00001_0_0_0_0_0_01.png``::

    s0001  subject ID        00001 image ID
    0      gender  (0 man, 1 woman)
    0      glasses (0 no, 1 yes)
    0      eye state (0 CLOSED, 1 OPEN)   <- our target
    0      reflections (0 none, 1 small, 2 big)
    0      lighting (0 bad, 1 good)
    01     sensor ID

Because the metadata (glasses, lighting, reflections) is kept, the evaluation
step can report accuracy *per condition* (objective 9 of the proposal).

Kaggle re-uploads that sort images into ``open/closed`` or ``awake/sleepy``
folders without the original names are also supported; then labels come from
the folder name and the split falls back to a stratified random split.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASS_NAMES = ["closed", "open"]          # index 0 = closed, 1 = open
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
MRL_PATTERN = re.compile(
    r"^s(?P<subject>\d+)_(?P<image>\d+)_(?P<gender>\d)_(?P<glasses>\d)_(?P<eye>\d)_"
    r"(?P<reflections>\d)_(?P<lighting>\d)_(?P<sensor>\d+)$"
)
FOLDER_LABELS = {"closed": 0, "close": 0, "sleepy": 0, "drowsy": 0,
                 "open": 1, "opened": 1, "awake": 1}


@dataclass
class Sample:
    path: str
    label: int                          # 0 closed, 1 open
    subject: str                        # person ID ("unknown" if not available)
    meta: dict = field(default_factory=dict)


def parse_mrl_name(path: Path) -> Sample | None:
    """Return a Sample from an MRL-style file name, or None if it does not match."""
    m = MRL_PATTERN.match(path.stem)
    if not m:
        return None
    g = m.groupdict()
    meta = {k: int(g[k]) for k in ("gender", "glasses", "reflections", "lighting", "sensor")}
    return Sample(str(path), int(g["eye"]), f"s{int(g['subject']):04d}", meta)


def label_from_folders(path: Path) -> int | None:
    """Look for a known class name in the parent folders (closest first)."""
    for parent in path.parents:
        label = FOLDER_LABELS.get(parent.name.lower())
        if label is not None:
            return label
    return None


def scan_dataset(root: str | Path) -> list[Sample]:
    """Recursively collect labelled samples under ``root``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}\n"
            "Download the MRL Eye Dataset first (see README -> 'Dataset')."
        )
    samples: list[Sample] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        s = parse_mrl_name(p)
        if s is None:
            label = label_from_folders(p)
            if label is None:
                continue
            s = Sample(str(p), label, "unknown")
        samples.append(s)
    if not samples:
        raise RuntimeError(f"No labelled images found under {root}")
    return samples


def limit_per_subject(samples: list[Sample], max_per_subject: int | None, seed: int) -> list[Sample]:
    """Keep at most N images per subject (balanced across classes) to cut compute."""
    if not max_per_subject:
        return samples
    rng = np.random.default_rng(seed)
    by_key: dict[tuple, list[Sample]] = {}
    for s in samples:
        by_key.setdefault((s.subject, s.label), []).append(s)
    kept = []
    for group in by_key.values():
        n = min(len(group), max_per_subject // 2)
        idx = rng.choice(len(group), size=n, replace=False)
        kept.extend(group[i] for i in sorted(idx))
    return kept


def subject_split(samples: list[Sample], val_frac: float, test_frac: float, seed: int):
    """Split so that no person appears in more than one split.

    Mixing frames of the same person across train and test leaks identity and
    gives over-optimistic accuracy; a subject-disjoint split avoids that.
    Falls back to a stratified random split when subject IDs are unknown.
    """
    subjects = sorted({s.subject for s in samples})
    rng = np.random.default_rng(seed)
    if subjects == ["unknown"] or len(subjects) < 3:
        from sklearn.model_selection import train_test_split

        labels = [s.label for s in samples]
        train, rest = train_test_split(samples, test_size=val_frac + test_frac,
                                       stratify=labels, random_state=seed)
        rel_test = test_frac / (val_frac + test_frac)
        val, test = train_test_split(rest, test_size=rel_test,
                                     stratify=[s.label for s in rest], random_state=seed)
        return train, val, test, "random-stratified"

    rng.shuffle(subjects)
    n = len(subjects)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    test_s = set(subjects[:n_test])
    val_s = set(subjects[n_test:n_test + n_val])
    train = [s for s in samples if s.subject not in test_s | val_s]
    val = [s for s in samples if s.subject in val_s]
    test = [s for s in samples if s.subject in test_s]
    return train, val, test, "subject-disjoint"


def class_weights(samples: list[Sample]) -> dict[int, float]:
    """Inverse-frequency class weights so the minority class is not ignored."""
    counts = np.bincount([s.label for s in samples], minlength=2).astype(float)
    total = counts.sum()
    return {i: float(total / (2 * c)) if c else 1.0 for i, c in enumerate(counts)}


def summarize(name: str, samples: list[Sample]) -> str:
    counts = np.bincount([s.label for s in samples], minlength=2)
    subj = len({s.subject for s in samples})
    return f"{name:<5} {len(samples):>6} images | closed {counts[0]:>6} | open {counts[1]:>6} | subjects {subj}"


# ----------------------------------------------------------------------------
# TensorFlow pipelines (imported lazily so the parsing above works without TF)
# ----------------------------------------------------------------------------
def make_dataset(samples: list[Sample], img_size: int, batch_size: int,
                 training: bool, augment: bool, seed: int):
    """Build a tf.data pipeline: decode -> grayscale -> resize -> [0,1] -> (augment)."""
    import tensorflow as tf

    paths = [s.path for s in samples]
    labels = [s.label for s in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=1, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size), antialias=True)
        return tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()  # uint8 cache is small
    if training:
        ds = ds.shuffle(min(len(samples), 20000), seed=seed, reshuffle_each_iteration=True)

    def to_float(img, label):
        return tf.cast(img, tf.float32) / 255.0, label

    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if training and augment:
        aug = build_augmenter(seed)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_augmenter(seed: int):
    """Augmentations that mimic webcam conditions (lighting, angle, mirror image)."""
    import tensorflow as tf
    from tensorflow.keras import layers

    pipeline = tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.06, seed=seed),
        layers.RandomZoom(0.1, seed=seed),
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0), seed=seed),
        layers.RandomContrast(0.3, seed=seed),
    ], name="augment")

    def apply(x, training=True):
        return tf.clip_by_value(pipeline(x, training=training), 0.0, 1.0)

    return apply


def load_splits(cfg: dict, logger=None):
    """Scan, subsample and split the dataset as described by the config."""
    from ..config import resolve

    d = cfg["data"]
    samples = scan_dataset(resolve(d["root"]))
    samples = limit_per_subject(samples, d.get("max_per_subject"), cfg["seed"])
    train, val, test, mode = subject_split(samples, d["val_subjects"], d["test_subjects"], cfg["seed"])
    if logger:
        logger.info("Split mode: %s", mode)
        for name, part in (("train", train), ("val", val), ("test", test)):
            logger.info(summarize(name, part))
    return train, val, test, mode
