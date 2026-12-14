#!/usr/bin/env python
"""Generate a synthetic, ADNI-shaped dataset for testing Stage 2 before access is approved.

Writes, under ``--out``:
    tables/ADNIMERGE.csv   multi-visit rows, real column names, SMC/EMCI/LMCI codes,
                           1.5T (ADNI1) vs 3T (ADNIGO/2) protocols, cognitive scores
    tables/APOERES.csv     APGEN1/APGEN2 keyed by RID (some missing, a few discordant)
    nifti/ADNI/<PTID>/...  zero-byte .nii files in the exact LONI IDA folder layout,
                           including repeat scans, out-of-window scans, localizers
                           and subjects without any scan

The .nii files are EMPTY. They exercise path parsing and scan selection only
and must not be passed to Stage 3. All values are random and none are real data.

Usage:
    python scripts/make_synthetic_adni.py --out data/synthetic --n 650
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DX_P = {"CN": 0.28, "SMC": 0.08, "EMCI": 0.20, "LMCI": 0.24, "AD": 0.20}
E4_P = {"CN": [0.72, 0.25, 0.03], "SMC": [0.65, 0.30, 0.05], "EMCI": [0.55, 0.37, 0.08],
        "LMCI": [0.45, 0.40, 0.15], "AD": [0.33, 0.47, 0.20]}
MMSE_MU = {"CN": 29, "SMC": 29, "EMCI": 28, "LMCI": 27, "AD": 23}


def _genotype(e4: int, rng: np.random.Generator) -> tuple[int, int]:
    others = rng.choice([2, 3], size=2, p=[0.12, 0.88])
    alleles = [4] * e4 + list(others[: 2 - e4])
    return tuple(sorted(alleles))


def make(out: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    nifti_root = out / "nifti" / "ADNI"
    rows, apoe_rows = [], []
    sites = rng.choice(np.arange(2, 140), size=45, replace=False)
    used_rids: set[int] = set()
    image_ids = iter(rng.permutation(np.arange(10_000, 2_000_000))[: n * 5].tolist())

    for _ in range(n):
        rid = int(rng.integers(1, 9999))
        while rid in used_rids:
            rid = int(rng.integers(1, 9999))
        used_rids.add(rid)
        site = int(rng.choice(sites))
        ptid = f"{site:03d}_S_{rid:04d}"
        dx = rng.choice(list(DX_P), p=list(DX_P.values()))
        # EMCI/SMC only exist from ADNIGO/2 onward (3T); ADNI1 used 1.5T
        if dx in {"EMCI", "SMC"}:
            prot = rng.choice(["ADNIGO", "ADNI2", "ADNI3"], p=[0.2, 0.6, 0.2])
        else:
            prot = rng.choice(["ADNI1", "ADNI2", "ADNI3"], p=[0.45, 0.4, 0.15])
        fs = "1.5 Tesla MRI" if prot == "ADNI1" and rng.random() < 0.9 else "3 Tesla MRI"
        e4 = int(rng.choice([0, 1, 2], p=E4_P[dx]))
        age = float(np.clip(rng.normal(73 if dx != "AD" else 75, 7), 55, 92))
        sex = rng.choice(["Male", "Female"])
        educ = int(np.clip(rng.normal(16, 2.8), 6, 20))
        start = {"ADNI1": "2005-09-01", "ADNIGO": "2009-09-01", "ADNI2": "2011-01-01", "ADNI3": "2016-09-01"}[prot]
        exam = pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(0, 900)))
        mmse = int(np.clip(rng.normal(MMSE_MU[dx], 1.5), 10, 30))
        cdrsb = float(np.clip(rng.normal({"CN": 0, "SMC": 0.1, "EMCI": 1.2, "LMCI": 1.6, "AD": 4.4}[dx], 0.8), 0, 18))
        adas13 = float(np.clip(rng.normal({"CN": 9, "SMC": 9, "EMCI": 13, "LMCI": 19, "AD": 30}[dx], 4), 0, 85))
        merge_e4 = e4 if rng.random() > 0.03 else np.nan
        educ_v = educ if rng.random() > 0.02 else np.nan

        for k, vis in enumerate(["bl", "m06", "m12", "m24"][: int(rng.integers(1, 5))]):
            rows.append({
                "RID": rid, "COLPROT": prot, "ORIGPROT": prot, "PTID": ptid, "SITE": site,
                "VISCODE": vis, "EXAMDATE": (exam + pd.Timedelta(days=182 * k)).date().isoformat(),
                "DX_bl": dx, "AGE": round(age, 1), "PTGENDER": sex, "PTEDUCAT": educ_v,
                "PTETHCAT": "Not Hisp/Latino", "PTRACCAT": "White", "APOE4": merge_e4,
                "MMSE": mmse - k, "CDRSB": cdrsb + 0.5 * k, "ADAS13": adas13 + k,
                "FLDSTRENG": fs, "FLDSTRENG_bl": fs,
                "DX": {"CN": "CN", "SMC": "CN", "EMCI": "MCI", "LMCI": "MCI", "AD": "Dementia"}[dx],
                "MMSE_bl": mmse, "CDRSB_bl": cdrsb, "ADAS13_bl": adas13,
                "Hippocampus": rng.normal(7000 if dx != "AD" else 5800, 800),
                "Hippocampus_bl": rng.normal(7000 if dx != "AD" else 5800, 800),
            })

        r = rng.random()
        if r > 0.04:  # ~4% have no APOERES record
            g = _genotype(e4, rng)
            if r > 0.995:  # rare discordant record vs ADNIMERGE
                g = _genotype(min(2, e4 + 1), rng)
            apoe_rows.append({"Phase": prot, "RID": rid, "VISCODE": "sc", "APGEN1": g[0], "APGEN2": g[1]})

        # ---------------- scans ----------------
        if rng.random() < 0.06:
            continue  # subject never downloaded / no scan
        desc = "MPRAGE" if prot in {"ADNI1", "ADNIGO", "ADNI2"} else "Accelerated_Sagittal_MPRAGE"
        if rng.random() < 0.2:
            desc = "IR-FSPGR" if prot != "ADNI3" else "Accelerated_Sagittal_IR-FSPGR"
        offset = int(rng.integers(-40, 15)) if rng.random() > 0.03 else int(rng.integers(200, 400))
        scans = [(desc, offset)]
        if rng.random() < 0.25:
            scans.append((f"{desc}_Repeat", offset))
        if rng.random() < 0.1:
            scans.append(("3-plane_localizer", offset))
        for d, off in scans:
            when = exam + pd.Timedelta(days=off, hours=int(rng.integers(8, 18)))
            image_id = int(next(image_ids))
            series_id = int(rng.integers(1_000, 900_000))
            folder = nifti_root / ptid / d / when.strftime("%Y-%m-%d_%H_%M_%S.0") / f"I{image_id}"
            folder.mkdir(parents=True, exist_ok=True)
            fname = f"ADNI_{ptid}_MR_{d}_br_raw_{when.strftime('%Y%m%d%H%M%S')}123_S{series_id}_I{image_id}.nii"
            (folder / fname).touch()

    pd.DataFrame(rows).to_csv(out / "tables" / "ADNIMERGE.csv", index=False)
    pd.DataFrame(apoe_rows).to_csv(out / "tables" / "APOERES.csv", index=False)
    print(f"Synthetic ADNI written to {out} ({n} subjects, {len(rows)} ADNIMERGE rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--n", type=int, default=650)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    make(a.out, a.n, a.seed)
