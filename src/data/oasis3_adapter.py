"""OASIS-3 adapter: converts OASIS-3 tables + downloaded T1w scans into the
same canonical cohort schema that ADNI produces, so splitting, auditing and
every later stage run unchanged (``python -m src.prepare_metadata --dataset oasis3``).

Use it to prototype while ADNI approval is pending, and later as optional
external validation. OASIS has no EMCI/LMCI labels, so staging is defined
from the global CDR at the clinical visit closest to the first MR session:

    CN  : CDR == 0
    MCI : CDR == 0.5   (very mild impairment — not identical to ADNI MCI;
                        state this in the thesis)
    AD  : CDR >= 1 and the clinician diagnosis matches ``ad_dx_regex``

CDR defines the label only. It is written to posthoc_cognitive.csv and
never used as a model input.

**Column names:** OASIS-3 spreadsheet names have changed between releases.
The defaults in ``config.yaml -> oasis3`` follow the current
OASIS3_data_files bundle. Check them against your downloaded data
dictionary and edit the config if they differ. The code reads names only
from the config.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OAS_ID_RE = re.compile(r"(OAS3\d{4})")
SESSION_DAY_RE = re.compile(r"(?:_MR_d|ses-d)(\d{4,5})")

DEFAULT_OASIS_CFG: dict[str, Any] = {
    "demographics_csv": "data/raw/oasis3/OASIS3_demographics.csv",
    "clinical_csv": "data/raw/oasis3/OASIS3_UDSb4_cdr.csv",
    "scans_dir": "data/raw/oasis3/scans",
    "cols": {
        "subject": "OASISID",
        "age_at_entry": "AgeatEntry",
        "sex": "GENDER",               # 1 = male, 2 = female
        "education": "EDUC",
        "apoe": "APOE",                # two-digit genotype, e.g. 33, 34, 44
        "clin_subject": "OASISID",
        "clin_days": "days_to_visit",
        "cdr": "CDRTOT",
        "dx": "dx1",
        "mmse": "MMSE",
    },
    "max_days_mr_to_clinical": 365,
    "ad_dx_regex": "(?:AD Dementia|Alzheimer|DAT)",
}


def _cfg(cfg: dict) -> dict:
    o = {**DEFAULT_OASIS_CFG, **cfg.get("oasis3", {})}
    o["cols"] = {**DEFAULT_OASIS_CFG["cols"], **cfg.get("oasis3", {}).get("cols", {})}
    return o


def _abs(cfg: dict, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else Path(cfg["repo_root"]) / pp


def apoe4_from_genotype(g: Any) -> float:
    """'34' / 34 / 'e3/e4' -> 1 ; returns NaN if not parseable."""
    digits = re.findall(r"[234]", str(g))
    return float(digits[:2].count("4")) if len(digits) >= 2 else np.nan


def index_oasis_t1(scans_dir: Path) -> pd.DataFrame:
    """Find T1w NIfTI files and parse subject and session day."""
    rows = []
    for f in list(scans_dir.rglob("*.nii.gz")) + list(scans_dir.rglob("*.nii")):
        if "t1w" not in f.name.lower():
            continue
        s = str(f)
        m_id, m_day = OAS_ID_RE.search(s), SESSION_DAY_RE.search(s)
        if not (m_id and m_day):
            continue
        fs = "unknown"
        sidecar = Path(re.sub(r"\.nii(\.gz)?$", ".json", s))
        if sidecar.exists():
            try:
                val = json.loads(sidecar.read_text()).get("MagneticFieldStrength")
                fs = "1.5T" if val and abs(float(val) - 1.5) < 0.2 else ("3T" if val and abs(float(val) - 3) < 0.2 else "unknown")
            except (ValueError, OSError):
                pass
        rows.append({"PTID": m_id.group(1), "mr_day": int(m_day.group(1)),
                     "nifti_relpath": f.resolve().relative_to(scans_dir.resolve()).as_posix(),
                     "image_description": f.name, "field_strength": fs})
    return pd.DataFrame(rows, columns=["PTID", "mr_day", "nifti_relpath", "image_description", "field_strength"])


def build_oasis3_cohort(cfg: dict, log, logger) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return ``(cohort_df, posthoc_df, stats)`` in the canonical schema."""
    o = _cfg(cfg)
    c = o["cols"]
    demo = pd.read_csv(_abs(cfg, o["demographics_csv"]))
    clin = pd.read_csv(_abs(cfg, o["clinical_csv"]))
    scans = index_oasis_t1(_abs(cfg, o["scans_dir"]))
    logger.info(f"OASIS-3: {len(demo)} demographic rows, {len(clin)} clinical rows, {len(scans)} T1w files")
    if scans.empty:
        raise FileNotFoundError(f"No T1w NIfTI files under {o['scans_dir']}")

    # Baseline = first MR session per subject (earliest day), first run in that session
    base = scans.sort_values(["PTID", "mr_day", "nifti_relpath"]).drop_duplicates("PTID")

    clin = clin.rename(columns={c["clin_subject"]: "PTID"})
    clin["clin_day"] = pd.to_numeric(clin[c["clin_days"]], errors="coerce")
    m = base.merge(clin, on="PTID", how="inner")
    m["gap"] = (m["clin_day"] - m["mr_day"]).abs()
    m = m.sort_values(["PTID", "gap"]).drop_duplicates("PTID")
    df = log.apply(m, m["gap"] <= o["max_days_mr_to_clinical"], "oasis_clinical_match",
                   f"no CDR visit within {o['max_days_mr_to_clinical']} days of first MR")

    cdr = pd.to_numeric(df[c["cdr"]], errors="coerce")
    dx = df[c["dx"]].astype(str) if c["dx"] in df else pd.Series("", index=df.index)
    is_ad_dx = dx.str.contains(o["ad_dx_regex"], case=False, regex=True)
    df["label"] = np.select([cdr == 0, cdr == 0.5, (cdr >= 1) & is_ad_dx], ["CN", "MCI", "AD"], default=None)
    df["DX_bl_raw"] = "CDR=" + cdr.astype(str) + "|" + dx
    df = log.apply(df, df["label"].notna(), "oasis_label", "CDR>=1 without AD diagnosis, or CDR missing")
    order = cfg["cohort"]["class_order"]
    df["label_idx"] = df["label"].map({k: i for i, k in enumerate(order)}).astype(int)

    demo = demo.rename(columns={c["subject"]: "PTID"})
    df = df.merge(demo, on="PTID", how="left", suffixes=("", "_demo"))
    df["APOE4"] = df[c["apoe"]].map(apoe4_from_genotype) if c["apoe"] in df else np.nan
    if cfg["cohort"]["drop_missing_apoe"]:
        df = log.apply(df, df["APOE4"].notna(), "missing_apoe", "APOE genotype unavailable")
    df["apoe4_carrier"] = np.where(df["APOE4"].isna(), np.nan, (df["APOE4"] >= 1).astype(float))
    df["AGE"] = pd.to_numeric(df[c["age_at_entry"]], errors="coerce") + df["mr_day"] / 365.25
    df["SEX"] = pd.to_numeric(df[c["sex"]], errors="coerce").map({1: 1.0, 2: 0.0})
    df["PTEDUCAT"] = pd.to_numeric(df.get(c["education"]), errors="coerce")
    df["RID"] = pd.NA
    df["SITE"] = "OASIS-3"
    df["ORIGPROT"] = "OASIS3"
    df["days_from_exam"] = df["mr_day"] - df["clin_day"]

    post_cols = [x for x in (c["cdr"], c.get("mmse")) if x and x in df.columns]
    posthoc = df[["PTID"] + post_cols].rename(columns={c["cdr"]: "CDR_global"})
    stats = {"t1w_files": int(len(scans)), "subjects_with_t1w": int(scans["PTID"].nunique())}
    return df, posthoc, stats
