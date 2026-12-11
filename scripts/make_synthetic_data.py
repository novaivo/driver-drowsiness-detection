"""Create a tiny fake dataset with MRL-style file names (for tests / CI only).

Open eyes are drawn as an ellipse with an iris, closed eyes as a curved lid
line. This is NOT a substitute for the real data - it only checks that the
whole pipeline (load -> split -> train -> evaluate -> export) runs.

Usage::

    python scripts/make_synthetic_data.py --out data/synthetic --subjects 8 --per-class 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def draw_eye(rng, is_open: bool, size: int = 80) -> np.ndarray:
    img = np.full((size, size), rng.integers(70, 160), np.uint8)
    cx, cy = size // 2 + rng.integers(-4, 5), size // 2 + rng.integers(-4, 5)
    w = int(rng.integers(22, 30))
    if is_open:
        h = int(rng.integers(10, 16))
        cv2.ellipse(img, (cx, cy), (w, h), 0, 0, 360, int(rng.integers(190, 240)), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), h - 2, int(rng.integers(20, 60)), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (cx, cy - 4), (w, 8), 0, 20, 160, int(rng.integers(20, 60)), 3, cv2.LINE_AA)
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--subjects", type=int, default=8)
    p.add_argument("--per-class", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    image_id = 0
    for s in range(1, a.subjects + 1):
        folder = out / f"s{s:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        glasses = int(s % 3 == 0)
        for state in (0, 1):
            for _ in range(a.per_class):
                image_id += 1
                name = f"s{s:04d}_{image_id:05d}_0_{glasses}_{state}_{rng.integers(0, 3)}_{rng.integers(0, 2)}_01.png"
                cv2.imwrite(str(folder / name), draw_eye(rng, bool(state)))
    print(f"Wrote {image_id} images to {out}")


if __name__ == "__main__":
    main()
