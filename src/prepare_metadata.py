#!/usr/bin/env python
"""Stage 2 — cohort curation and leak-free PTID-level splitting.

Pipeline:
    1. Load ADNIMERGE.csv and keep one baseline row per subject (VISCODE bl/sc).
    2. Map DX_bl -> CN / MCI (EMCI+LMCI) / AD and exclude SMC.
    3. Attach APOE e4 allele count from APOERES.csv (APGEN1/APGEN2, keyed by RID),
       cross-checked against ADNIMERGE.APOE4.
    4. Index downloaded NIfTI files and select ONE baseline T1 per subject.
    5. Audit confounds: class x field strength (1.5T/3T), site and ADNI protocol.
    6. Build the 70/15/15 dev split and 5-fold CV with StratifiedGroupKFold.
    7. Run assertions proving zero PTID leakage and no cognitive-score inputs.
    8. Write cohort.csv, splits.csv, posthoc_cognitive.csv, exclusions.csv,
       audit_report.md and split_manifest.json to ``paths.metadata_dir``.

Raw tabular values are written with NaNs intact: imputation/scaling happen
later, per split, on training rows only (see ``src/data/tabular.py``).

Usage (from the repository root):
    python -m src.prepare_metadata --config config.yaml
    python -m src.prepare_metadata --dataset oasis3
    python -m src.prepare_metadata --no-require-image   # tables only, before scans arrive
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

if __package__ in (None, ""):  # allow `python src/prepare_metadata.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.nifti_index import index_nifti_files, merge_ida_collection, select_baseline_scan
from src.data.splits import (assert_cv_valid, assert_no_leakage, ids_hash, make_cv_splits,
                             make_dev_split, make_strata)
from src.utils.config import load_config, set_global_seed
from src.utils.logging_utils import get_logger

ADNIMERGE_REQUIRED = ["RID", "PTID", "VISCODE", "EXAMDATE", "DX_bl", "AGE", "PTGENDER", "PTEDUCAT"]

#: Columns written to cohort.csv. Model input files are built from these only.
COHORT_COLUMNS = [
    "PTID", "RID", "label", "label_idx", "DX_bl_raw",
    "APOE4", "apoe4_carrier", "AGE", "SEX", "PTEDUCAT",
    "field_strength", "SITE", "ORIGPROT", "EXAMDATE",
    "image_id", "image_description", "acq_date", "days_from_exam", "nifti_relpath",
]
TABULAR_FEATURES = ["APOE4", "AGE", "SEX", "PTEDUCAT"]


# =============================================================================
# Exclusion bookkeeping
# =============================================================================
class ExclusionLog:
    """Records every subject dropped and why, for the CONSORT-style report."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.dropped: list[pd.DataFrame] = []

    def apply(self, df: pd.DataFrame, keep: pd.Series, step: str, reason: str) -> pd.DataFrame:
        keep = keep.fillna(False).astype(bool)
        gone = df.loc[~keep, ["PTID"]].assign(step=step, reason=reason)
        if "DX_bl" in df:
            gone["DX_bl"] = df.loc[~keep, "DX_bl"].values
        self.dropped.append(gone)
        self.steps.append({"step": step, "reason": reason,
                           "n_before": int(len(df)), "n_dropped": int((~keep).sum()),
                           "n_after": int(keep.sum())})
        return df.loc[keep].copy()

    def frame(self) -> pd.DataFrame:
        cols = ["PTID", "step", "reason", "DX_bl"]
        return pd.concat(self.dropped, ignore_index=True).reindex(columns=cols) if self.dropped \
            else pd.DataFrame(columns=cols)


# =============================================================================
# Loading & harmonising tables
# =============================================================================
def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}. "
                       f"Check you downloaded the right table (see docs/02_adni_download_guide.md).")


def load_adnimerge_baseline(path: Path, viscodes: list[str], log: ExclusionLog, logger) -> pd.DataFrame:
    """Load ADNIMERGE and return exactly one baseline row per PTID."""
    if not path.exists():
        raise FileNotFoundError(f"ADNIMERGE not found at {path}")
    df = pd.read_csv(path, low_memory=False)
    _require(df, ADNIMERGE_REQUIRED, "ADNIMERGE.csv")
    logger.info(f"ADNIMERGE: {len(df):,} rows, {df['PTID'].nunique():,} subjects")

    df["VISCODE"] = df["VISCODE"].astype(str).str.strip().str.lower()
    df = df[df["VISCODE"].isin([v.lower() for v in viscodes])].copy()
    # Prefer 'bl' over 'sc' if a subject has both
    df["_vis_rank"] = df["VISCODE"].map({v.lower(): i for i, v in enumerate(viscodes)})
    df = df.sort_values(["PTID", "_vis_rank"]).drop_duplicates("PTID", keep="first").drop(columns="_vis_rank")
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
    df["RID"] = pd.to_numeric(df["RID"], errors="coerce").astype("Int64")

    # PTID ends in the 4-digit RID in ADNI (e.g. 002_S_0295 <-> RID 295)
    suffix = pd.to_numeric(df["PTID"].astype(str).str[-4:], errors="coerce").astype("Int64")
    mismatch = (suffix != df["RID"]).fillna(True)
    assert not mismatch.any(), f"PTID/RID mismatch for: {df.loc[mismatch, 'PTID'].tolist()[:5]}"
    assert df["PTID"].is_unique

    log.steps.append({"step": "baseline_rows", "reason": f"VISCODE in {viscodes}",
                      "n_before": None, "n_dropped": None, "n_after": int(len(df))})
    logger.info(f"Baseline rows ({'/'.join(viscodes)}): {len(df):,} subjects")
    return df


def map_labels(df: pd.DataFrame, cohort_cfg: dict, log: ExclusionLog, logger) -> pd.DataFrame:
    """Map DX_bl to CN/MCI/AD; drop SMC and unknown diagnoses."""
    raw = df["DX_bl"].astype(str).str.strip()
    df["DX_bl_raw"] = raw
    excluded = set(cohort_cfg["excluded_labels"])
    df = log.apply(df, ~raw.isin(excluded), "exclude_smc", f"DX_bl in {sorted(excluded)}")
    df["label"] = df["DX_bl_raw"].map(cohort_cfg["label_map"])
    df = log.apply(df, df["label"].notna(), "unknown_dx", "DX_bl missing or not in label_map")
    order = cohort_cfg["class_order"]
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(order)}).astype(int)
    logger.info("Label counts after mapping: " + ", ".join(
        f"{c}={int((df['label'] == c).sum())}" for c in order))
    return df


def _apoe4_from_apoeres(apoeres: pd.DataFrame) -> pd.Series:
    """Return APOE e4 allele count per RID from APGEN1/APGEN2 (or GENOTYPE '3/4')."""
    a = apoeres.copy()
    if {"APGEN1", "APGEN2"}.issubset(a.columns):
        g1 = pd.to_numeric(a["APGEN1"], errors="coerce")
        g2 = pd.to_numeric(a["APGEN2"], errors="coerce")
    elif "GENOTYPE" in a.columns:
        parts = a["GENOTYPE"].astype(str).str.extract(r"(\d)\D*(\d)")
        g1, g2 = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
    else:
        raise KeyError("APOERES.csv needs APGEN1/APGEN2 or GENOTYPE columns")
    valid = g1.isin([2, 3, 4]) & g2.isin([2, 3, 4])
    a["APOE4_res"] = np.where(valid, (g1 == 4).astype(int) + (g2 == 4).astype(int), np.nan)
    a["RID"] = pd.to_numeric(a["RID"], errors="coerce").astype("Int64")
    a = a.dropna(subset=["RID", "APOE4_res"])
    # Genotype is time-invariant. If a subject has conflicting records, mark NaN.
    agg = a.groupby("RID")["APOE4_res"].agg(["nunique", "first"])
    return agg["first"].where(agg["nunique"] == 1)


def attach_apoe(df: pd.DataFrame, apoeres_path: Path | None, source: str, drop_missing: bool,
                log: ExclusionLog, logger) -> tuple[pd.DataFrame, dict]:
    """Attach APOE4 (0/1/2) with APOERES as primary source and ADNIMERGE as fallback."""
    stats: dict[str, Any] = {}
    merge_apoe = pd.to_numeric(df.get("APOE4"), errors="coerce") if "APOE4" in df else pd.Series(np.nan, index=df.index)
    res_apoe = pd.Series(np.nan, index=df.index)
    if source != "adnimerge_only":
        if apoeres_path is None or not apoeres_path.exists():
            if source == "apoeres_only":
                raise FileNotFoundError(f"APOERES not found at {apoeres_path}")
            logger.warning("APOERES.csv not found — falling back to ADNIMERGE.APOE4 only")
        else:
            per_rid = _apoe4_from_apoeres(pd.read_csv(apoeres_path, low_memory=False))
            res_apoe = df["RID"].map(per_rid).astype(float)

    both = res_apoe.notna() & merge_apoe.notna()
    discord = both & (res_apoe != merge_apoe)
    stats["apoeres_available"] = int(res_apoe.notna().sum())
    stats["adnimerge_available"] = int(merge_apoe.notna().sum())
    stats["discordant_apoeres_vs_adnimerge"] = int(discord.sum())
    if discord.any():
        logger.warning(f"{int(discord.sum())} subjects have APOERES != ADNIMERGE.APOE4; "
                       f"APOERES is used (source='{source}').")

    if source == "apoeres_then_adnimerge":
        apoe = res_apoe.fillna(merge_apoe)
    elif source == "apoeres_only":
        apoe = res_apoe
    else:
        apoe = merge_apoe
    df["APOE4"] = apoe
    if drop_missing:
        df = log.apply(df, df["APOE4"].notna(), "missing_apoe", "APOE e4 genotype unavailable")
    assert df["APOE4"].dropna().isin([0, 1, 2]).all(), "APOE4 must be 0/1/2"
    df["apoe4_carrier"] = np.where(df["APOE4"].isna(), np.nan, (df["APOE4"] >= 1).astype(float))
    return df, stats


def harmonise_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Encode SEX (1=Male, 0=Female) and field strength (1.5T/3T/unknown)."""
    sex = df["PTGENDER"].astype(str).str.strip().str.lower()
    df["SEX"] = sex.map({"male": 1.0, "female": 0.0, "1": 1.0, "2": 0.0})
    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["PTEDUCAT"] = pd.to_numeric(df["PTEDUCAT"], errors="coerce")

    fs_src = None
    for c in ("FLDSTRENG_bl", "FLDSTRENG"):
        if c in df.columns:
            fs_src = df[c] if fs_src is None else fs_src.fillna(df[c])
    df["field_strength"] = (fs_src.map(_parse_field_strength) if fs_src is not None else "unknown")
    for c in ("SITE", "ORIGPROT"):
        if c not in df.columns:
            df[c] = np.nan
    return df


def _parse_field_strength(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    s = str(val).lower()
    if "1.5" in s:
        return "1.5T"
    if re.search(r"(^|[^\d.])3(\.0)?([^\d]|$)", s):
        return "3T"
    return "unknown"


def attach_images(df: pd.DataFrame, cfg: dict, require_image: bool, log: ExclusionLog,
                  out_dir: Path, logger) -> tuple[pd.DataFrame, dict]:
    """Index NIfTI files and keep one baseline T1 per subject."""
    img_cfg = cfg["images"]
    root = cfg["paths_abs"]["adni_nifti_root"]
    index = index_nifti_files(root, img_cfg["file_glob"])
    index = merge_ida_collection(index, cfg["paths_abs"].get("ida_collection_csv"))
    stats = {"nifti_files_found": int(len(index)),
             "subjects_with_any_nifti": int(index["PTID"].nunique()) if len(index) else 0}
    logger.info(f"NIfTI index: {stats['nifti_files_found']} files for "
                f"{stats['subjects_with_any_nifti']} subjects under {root}")

    index = index[index["PTID"].isin(df["PTID"])]
    selected, rejected = select_baseline_scan(
        index, df.set_index("PTID")["EXAMDATE"],
        img_cfg["include_description_regex"], img_cfg["exclude_description_regex"],
        int(img_cfg["max_days_from_baseline"]), bool(img_cfg["prefer_non_repeat"]))
    if len(rejected):
        rejected.to_csv(out_dir / "rejected_scans.csv", index=False)
    stats["scans_rejected"] = int(len(rejected))

    keep_cols = ["PTID", "image_id", "image_description", "acq_date", "days_from_exam", "nifti_relpath"]
    df = df.merge(selected[keep_cols] if len(selected) else pd.DataFrame(columns=keep_cols),
                  on="PTID", how="left")
    if require_image:
        if stats["nifti_files_found"] == 0:
            raise FileNotFoundError(
                f"No NIfTI files under {root}. Download scans first, or rerun with "
                f"--no-require-image to build a tables-only cohort.")
        df = log.apply(df, df["nifti_relpath"].notna(), "no_baseline_t1",
                       "no T1 scan within the baseline window")
        assert df["nifti_relpath"].notna().all()
        assert df["image_id"].is_unique, "the same image is assigned to two subjects"
    return df, stats


# =============================================================================
# OASIS-3 path (fallback / external validation)
# =============================================================================
def build_oasis3_cohort(cfg: dict, log: ExclusionLog, logger) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from src.data.oasis3_adapter import build_oasis3_cohort as _build
    return _build(cfg, log, logger)


# =============================================================================
# Audits
# =============================================================================
def crosstab_with_test(df: pd.DataFrame, col: str, class_order: list[str]) -> tuple[pd.DataFrame, dict]:
    """Class x confound table with chi-square test and Cramér's V."""
    ct = pd.crosstab(df[col].fillna("NA").astype(str), df["label"]).reindex(columns=class_order, fill_value=0)
    ct_nz = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    res: dict[str, Any] = {"variable": col}
    if ct_nz.shape[0] >= 2 and ct_nz.shape[1] >= 2:
        chi2, p, dof, _ = chi2_contingency(ct_nz.values)
        n = ct_nz.values.sum()
        v = float(np.sqrt(chi2 / (n * (min(ct_nz.shape) - 1))))
        res.update(chi2=float(chi2), dof=int(dof), p_value=float(p), cramers_v=v)
    return ct, res


def split_distribution(cohort: pd.DataFrame, assign: pd.DataFrame, by: str, class_order: list[str]) -> pd.DataFrame:
    m = assign.merge(cohort[["PTID", "label", by]], on="PTID")
    return pd.crosstab([m["partition"], m[by].fillna("NA").astype(str)], m["label"]).reindex(
        columns=class_order, fill_value=0)


def check_no_forbidden_features(columns: list[str], patterns: list[str]) -> None:
    """Fail if a cognitive score / diagnosis / derived biomarker is a model input."""
    bad = [c for c in columns for p in patterns if re.search(p, c, flags=re.IGNORECASE)]
    assert not bad, f"Forbidden (leaky) columns present in model inputs: {sorted(set(bad))}"


def _md_table(df: pd.DataFrame) -> str:
    """Small Markdown table writer (avoids the optional 'tabulate' dependency)."""
    df = df.reset_index()
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                       for v in row) + " |")
    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================
def run(cfg: dict, dataset: str, require_image: bool, logger) -> dict:
    out_dir: Path = cfg["paths_abs"]["metadata_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)
    ccfg, scfg = cfg["cohort"], cfg["splits"]
    class_order = ccfg["class_order"]
    log = ExclusionLog()
    stats: dict[str, Any] = {}

    # ---------------- 1–4: build cohort ----------------
    if dataset == "adni":
        df = load_adnimerge_baseline(cfg["paths_abs"]["adnimerge_csv"], ccfg["baseline_viscodes"], log, logger)
        df = map_labels(df, ccfg, log, logger)
        df, apoe_stats = attach_apoe(df, cfg["paths_abs"].get("apoeres_csv"), ccfg["apoe_source"],
                                     ccfg["drop_missing_apoe"], log, logger)
        stats["apoe"] = apoe_stats
        df = harmonise_covariates(df)
        posthoc_cols = [c for c in ccfg["posthoc_columns"] if c in df.columns]
        posthoc = df[["PTID"] + posthoc_cols].copy()
        df, img_stats = attach_images(df, cfg, require_image, log, out_dir, logger)
        stats["images"] = img_stats
    elif dataset == "oasis3":
        df, posthoc, oasis_stats = build_oasis3_cohort(cfg, log, logger)
        stats["oasis3"] = oasis_stats
    else:
        raise ValueError(f"unknown dataset '{dataset}'")

    cohort = df.reindex(columns=COHORT_COLUMNS).sort_values("PTID").reset_index(drop=True)
    posthoc = posthoc[posthoc["PTID"].isin(cohort["PTID"])].sort_values("PTID").reset_index(drop=True)
    n = len(cohort)
    lo, hi = ccfg["expected_n_range"]
    if not lo <= n <= hi:
        logger.warning(f"Final cohort n={n} is outside the expected range {lo}–{hi}.")
    assert n > 0, "empty cohort"
    assert cohort["PTID"].is_unique, "cohort must have exactly one row per PTID"
    assert set(cohort["label"]) <= set(class_order)

    # ---------------- leakage guard: no cognitive scores as inputs ----------------
    check_no_forbidden_features(TABULAR_FEATURES, ccfg["forbidden_feature_patterns"])
    check_no_forbidden_features([c for c in cohort.columns if c not in {"label", "label_idx", "DX_bl_raw"}],
                                ccfg["forbidden_feature_patterns"])
    assert not set(posthoc.columns[1:]) & set(cohort.columns), "post-hoc scores leaked into cohort.csv"

    # ---------------- 6: splits ----------------
    group_col = scfg["group_column"]
    strat_cols = list(scfg["stratify_on"])
    if cohort["apoe4_carrier"].isna().any() and "apoe4_carrier" in strat_cols:
        cohort["_carrier_str"] = cohort["apoe4_carrier"].map({0.0: "0", 1.0: "1"}).fillna("NA")
        strat_cols = ["_carrier_str" if c == "apoe4_carrier" else c for c in strat_cols]
    strata = make_strata(cohort, strat_cols, min_count=int(scfg["dev_resolution_bins"]))
    cohort = cohort.drop(columns="_carrier_str", errors="ignore")

    cohort["dev_split"] = make_dev_split(cohort, strata, group_col, scfg["dev_fractions"],
                                         int(scfg["dev_resolution_bins"]), seed)
    dev_long = cohort[[group_col, "dev_split"]].rename(columns={"dev_split": "partition"})
    assert_no_leakage(dev_long, cohort[group_col], group_col, scheme="dev 70/15/15")

    cv = make_cv_splits(cohort, strata, group_col, int(scfg["cv_folds"]),
                        float(scfg["cv_inner_val_fraction"]), seed)
    assert_cv_valid(cv, cohort[group_col], int(scfg["cv_folds"]), group_col)
    cohort["cv_test_fold"] = cohort[group_col].map(cv[cv["partition"] == "test"].set_index(group_col)["fold"])
    logger.info("Leakage checks passed: dev split + all CV folds have zero PTID overlap.")

    splits_long = pd.concat([
        dev_long.assign(scheme="dev", fold=0),
        cv.assign(scheme="cv5"),
    ], ignore_index=True)[["scheme", "fold", group_col, "partition"]]

    # ---------------- 5: audits ----------------
    audit_tables: dict[str, pd.DataFrame] = {}
    tests: list[dict] = []
    for col in cfg["confounds"]["audit_columns"]:
        if col in cohort and cohort[col].notna().any():
            ct, res = crosstab_with_test(cohort, col, class_order)
            audit_tables[col] = ct
            tests.append(res)
    carrier_ct, carrier_res = crosstab_with_test(
        cohort.assign(apoe4_carrier=cohort["apoe4_carrier"].map({0.0: "non-carrier", 1.0: "carrier"})),
        "apoe4_carrier", class_order)
    audit_tables["apoe4_carrier"] = carrier_ct
    tests.append(carrier_res)

    dev_dist = split_distribution(cohort, dev_long, "field_strength", class_order)
    dev_frac = cohort["dev_split"].value_counts(normalize=True).reindex(list(("train", "val", "test")))

    # ---------------- 8: write outputs ----------------
    cohort_out = cohort.copy()
    for c in ("image_id", "RID", "days_from_exam"):
        cohort_out[c] = pd.to_numeric(cohort_out[c], errors="coerce").astype("Int64")
    for c in ("EXAMDATE", "acq_date"):
        cohort_out[c] = pd.to_datetime(cohort_out[c], errors="coerce").dt.strftime("%Y-%m-%d")
    cohort_out.to_csv(out_dir / "cohort.csv", index=False)
    splits_long.to_csv(out_dir / "splits.csv", index=False)
    posthoc.to_csv(out_dir / "posthoc_cognitive.csv", index=False)
    log.frame().to_csv(out_dir / "exclusions.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset, "seed": seed, "n_subjects": n,
        "class_counts": cohort["label"].value_counts().reindex(class_order).astype(int).to_dict(),
        "stratified_on": strat_cols,
        "dev": {p: {"n": int((cohort["dev_split"] == p).sum()),
                    "ptid_hash": ids_hash(cohort.loc[cohort["dev_split"] == p, group_col])}
                for p in ("train", "val", "test")},
        "cv5": {int(f): {p: {"n": int(((cv["fold"] == f) & (cv["partition"] == p)).sum()),
                             "ptid_hash": ids_hash(cv.loc[(cv["fold"] == f) & (cv["partition"] == p), group_col])}
                         for p in ("train", "val", "test")}
                for f in sorted(cv["fold"].unique())},
        "leakage_checks": "PASSED",
        "confound_tests": tests,
        "exclusion_steps": log.steps,
        "stats": stats,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    report = [
        f"# Cohort & split audit — {dataset.upper()}",
        f"_Generated {manifest['created_utc']} · seed {seed}_",
        "",
        "## Final cohort",
        _md_table(cohort["label"].value_counts().reindex(class_order).rename("n").to_frame()),
        "",
        "## Exclusion flow",
        _md_table(pd.DataFrame(log.steps).set_index("step")),
        "",
        "## Dev split (70/15/15) — achieved fractions",
        _md_table(dev_frac.rename("fraction").to_frame()),
        "",
        "## Dev split by field strength × class",
        _md_table(dev_dist),
        "",
        "## Confound tests (class vs variable, χ²)",
        _md_table(pd.DataFrame(tests).set_index("variable")),
        "",
        "Cramér's V > 0.1 is worth reporting; > 0.3 means the variable can partly predict the class "
        "by itself and must be checked in Stage 4 (e.g. stratified metrics by field strength).",
        "",
    ]
    for name, ct in audit_tables.items():
        if name == "SITE" and len(ct) > 15:
            single = ct[(ct > 0).sum(axis=1) == 1]
            report += [f"## Class × {name}", f"{len(ct)} sites; {len(single)} contribute only one class.", "",
                       _md_table(ct), ""]
        else:
            report += [f"## Class × {name}", _md_table(ct), ""]
    report += ["## Leakage checks", "- Zero PTID overlap across train/val/test for the dev split: **PASSED**",
               f"- Zero PTID overlap in each of {scfg['cv_folds']} CV folds; every subject tested once: **PASSED**",
               "- No cognitive score, diagnosis or FreeSurfer volume among model inputs: **PASSED**",
               "- Tabular values stored raw; imputers/scalers are fit per split on training rows only."]
    (out_dir / "audit_report.md").write_text("\n".join(report), encoding="utf-8")

    logger.info(f"Wrote outputs to {out_dir}")
    for p, info in manifest["dev"].items():
        logger.info(f"  dev {p:<5}: n={info['n']}")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None, help="path to config.yaml (default: repo root)")
    ap.add_argument("--dataset", choices=["adni", "oasis3"], default=None,
                    help="override project.dataset in the config")
    ap.add_argument("--no-require-image", action="store_true",
                    help="build a tables-only cohort (e.g. before scans are downloaded)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    dataset = args.dataset or cfg["project"]["dataset"]
    require_image = bool(cfg["cohort"]["require_image"]) and not args.no_require_image
    logger = get_logger("prepare_metadata", cfg["paths_abs"]["metadata_dir"] / "prepare_metadata.log")
    try:
        run(cfg, dataset, require_image, logger)
    except AssertionError as e:
        logger.error(f"LEAKAGE / INTEGRITY CHECK FAILED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
