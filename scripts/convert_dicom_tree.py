#!/usr/bin/env python
"""Convert an IDA DICOM download into NIfTI while keeping the IDA folder layout.

Use this only if IDA gives you DICOM instead of NIfTI. For each image folder
``ADNI/<PTID>/<Desc>/<YYYY-MM-DD_HH_MM_SS.0>/I<ImageID>/`` that holds *.dcm
files, dcm2niix writes::

    ADNI_<PTID>_MR_<Desc>_br_raw_<YYYYMMDDHHMMSS>000_S0_I<ImageID>.nii

into that same folder, which ``src/data/nifti_index.py`` parses unchanged.

Requires the dcm2niix executable on PATH
(Windows: download the release zip from https://github.com/rordenlab/dcm2niix/releases,
unzip, and add the folder to PATH, or ``pip install dcm2niix``).

Usage:
    python scripts/convert_dicom_tree.py --root data/raw/adni/nifti
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

PTID_RE = re.compile(r"^\d{3}_S_\d{4}$")
DATE_DIR_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})_(\d{2})_(\d{2})")
IMG_DIR_RE = re.compile(r"^I(\d+)$")


def convert(root: Path, overwrite: bool = False) -> None:
    exe = shutil.which("dcm2niix")
    if exe is None:
        raise SystemExit("dcm2niix not found on PATH (see the docstring for install steps).")
    n_ok = n_skip = n_fail = 0
    for img_dir in sorted(p for p in root.rglob("I*") if p.is_dir() and IMG_DIR_RE.match(p.name)):
        if not any(img_dir.glob("*.dcm")):
            continue
        parts = img_dir.parts
        try:
            date_m = DATE_DIR_RE.match(parts[-2])
            desc, ptid = parts[-3], parts[-4]
            assert PTID_RE.match(ptid) and date_m
        except (IndexError, AssertionError):
            print(f"[skip] unexpected layout: {img_dir}")
            n_skip += 1
            continue
        stamp = "".join(date_m.groups())
        image_id = IMG_DIR_RE.match(img_dir.name).group(1)
        name = f"ADNI_{ptid}_MR_{desc}_br_raw_{stamp}000_S0_I{image_id}"
        if (img_dir / f"{name}.nii").exists() and not overwrite:
            n_skip += 1
            continue
        res = subprocess.run([exe, "-z", "n", "-b", "y", "-f", name, "-o", str(img_dir), str(img_dir)],
                             capture_output=True, text=True)
        if res.returncode == 0 and (img_dir / f"{name}.nii").exists():
            n_ok += 1
        else:
            n_fail += 1
            print(f"[fail] {img_dir}\n{res.stderr[-400:]}")
    print(f"converted={n_ok} skipped={n_skip} failed={n_fail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/adni/nifti"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    convert(a.root, a.overwrite)
