"""Tests for dataset parsing/splitting and landmark features."""
from pathlib import Path

import numpy as np

from drowsiness.data.dataset import (Sample, class_weights, label_from_folders, limit_per_subject,
                                     parse_mrl_name, subject_split)
from drowsiness.inference.landmarks import crop_eye, eye_aspect_ratio


def test_parse_mrl_name():
    s = parse_mrl_name(Path("s0012_00042_1_1_0_2_0_01.png"))
    assert s.subject == "s0012" and s.label == 0
    assert s.meta == {"gender": 1, "glasses": 1, "reflections": 2, "lighting": 0, "sensor": 1}
    assert parse_mrl_name(Path("random_name.png")) is None


def test_label_from_folders():
    assert label_from_folders(Path("data/train/Closed/img1.png")) == 0
    assert label_from_folders(Path("data/val/awake/img1.png")) == 1
    assert label_from_folders(Path("data/other/img1.png")) is None


def make_samples(n_subjects=10, per=20):
    return [Sample(f"s{s}_{i}.png", i % 2, f"s{s:04d}") for s in range(n_subjects) for i in range(per)]


def test_subject_split_is_disjoint():
    train, val, test, mode = subject_split(make_samples(), 0.2, 0.2, seed=1)
    assert mode == "subject-disjoint"
    subj = [{s.subject for s in part} for part in (train, val, test)]
    assert not (subj[0] & subj[1]) and not (subj[0] & subj[2]) and not (subj[1] & subj[2])
    assert len(train) + len(val) + len(test) == 200


def test_split_is_reproducible():
    a = subject_split(make_samples(), 0.2, 0.2, seed=7)[2]
    b = subject_split(make_samples(), 0.2, 0.2, seed=7)[2]
    assert [s.path for s in a] == [s.path for s in b]


def test_limit_per_subject_balanced():
    kept = limit_per_subject(make_samples(per=50), 10, seed=0)
    assert len(kept) == 10 * 10
    assert sum(s.label for s in kept) == 50


def test_class_weights_inverse_frequency():
    samples = [Sample("a", 0, "x")] * 30 + [Sample("b", 1, "x")] * 10
    w = class_weights(samples)
    assert w[1] > w[0]


def test_ear_open_vs_closed():
    open_eye = np.array([[0, 0], [3, -2], [7, -2], [10, 0], [7, 2], [3, 2]], float)
    closed_eye = np.array([[0, 0], [3, -0.3], [7, -0.3], [10, 0], [7, 0.3], [3, 0.3]], float)
    assert eye_aspect_ratio(open_eye) > 0.3 > eye_aspect_ratio(closed_eye)


def test_crop_eye_shape_and_range():
    gray = (np.random.rand(240, 320) * 255).astype(np.uint8)
    pts = np.array([[140, 100], [180, 100], [160, 90], [160, 110]], float)
    crop, box = crop_eye(gray, pts, 64)
    assert crop.shape == (64, 64, 1) and 0 <= crop.min() and crop.max() <= 1
    assert crop_eye(gray, np.array([[400, 400], [401, 401]], float))[0] is None
