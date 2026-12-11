"""Download and extract the MRL Eye Dataset (~325 MB, 84,898 images).

Usage::

    python scripts/download_mrl.py            # -> data/mrlEyes_2018_01/

If the official server is slow or down, download the Kaggle copy instead
(see README -> Dataset) and unzip it into ``data/``; the loader accepts both.
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def progress(block, block_size, total):
    done = block * block_size
    if total > 0:
        pct = min(100, done * 100 // total)
        sys.stdout.write(f"\r  {pct:3d}%  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
        sys.stdout.flush()


def main():
    DATA.mkdir(exist_ok=True)
    zip_path = DATA / "mrlEyes_2018_01.zip"
    if (DATA / "mrlEyes_2018_01").exists():
        print("Dataset already present:", DATA / "mrlEyes_2018_01")
        return
    if not zip_path.exists():
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, zip_path, progress)
        print()
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
    print("Done ->", DATA / "mrlEyes_2018_01")


if __name__ == "__main__":
    main()
