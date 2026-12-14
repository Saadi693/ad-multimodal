"""Tests for Stage 2. Run from the repo root:  pytest -q

They use the synthetic ADNI generator, so no real ADNI data is needed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.nifti_index import parse_adni_nifti_path, select_baseline_scan  # noqa: E402
from src.data.splits import assert_cv_valid, assert_no_leakage  # noqa: E402
from src.data.tabular import TabularPreprocessor  # noqa: E402
from src.prepare_metadata import _parse_field_strength, check_no_forbidden_features, main  # noqa: E402


# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory) -> Path:
    """Generate synthetic ADNI data, run prepare_metadata, return metadata dir."""
    base = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_adni.py"),
                    "--out", str(base), "--n", "600", "--seed", "11"], check=True)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["paths"].update({
        "adnimerge_csv": str(base / "tables" / "ADNIMERGE.csv"),
        "apoeres_csv": str(base / "tables" / "APOERES.csv"),
        "adni_nifti_root": str(base / "nifti"),
        "metadata_dir": str(base / "metadata"),
    })
    cfg_path = base / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(cfg_path)]) == 0
    return base / "metadata"


# --------------------------- end-to-end ------------------------------------
def test_outputs_exist(synthetic_run):
    for f in ("cohort.csv", "splits.csv", "posthoc_cognitive.csv", "exclusions.csv",
              "audit_report.md", "split_manifest.json"):
        assert (synthetic_run / f).exists(), f


def test_labels_and_smc(synthetic_run):
    cohort = pd.read_csv(synthetic_run / "cohort.csv")
    assert set(cohort["label"]) == {"CN", "MCI", "AD"}
    assert "SMC" not in set(cohort["DX_bl_raw"])
    assert set(cohort.loc[cohort.label == "MCI", "DX_bl_raw"]) <= {"EMCI", "LMCI", "MCI"}
    assert cohort["PTID"].is_unique
    assert cohort["APOE4"].isin([0, 1, 2]).all()


def test_no_cognitive_scores_in_cohort(synthetic_run):
    cohort = pd.read_csv(synthetic_run / "cohort.csv")
    for bad in ("MMSE", "CDR", "ADAS", "Hippocampus"):
        assert not any(bad.lower() in c.lower() for c in cohort.columns), bad
    post = pd.read_csv(synthetic_run / "posthoc_cognitive.csv")
    assert "MMSE_bl" in post.columns and set(post["PTID"]) == set(cohort["PTID"])


def test_dev_split_fractions_and_leakage(synthetic_run):
    cohort = pd.read_csv(synthetic_run / "cohort.csv")
    splits = pd.read_csv(synthetic_run / "splits.csv")
    dev = splits[splits.scheme == "dev"]
    assert_no_leakage(dev, cohort["PTID"])
    frac = dev["partition"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.03 and abs(frac["val"] - 0.15) < 0.03 and abs(frac["test"] - 0.15) < 0.03


def test_cv_folds(synthetic_run):
    cohort = pd.read_csv(synthetic_run / "cohort.csv")
    cv = pd.read_csv(synthetic_run / "splits.csv").query("scheme == 'cv5'")
    assert_cv_valid(cv, cohort["PTID"], 5)


def test_class_balance_preserved(synthetic_run):
    cohort = pd.read_csv(synthetic_run / "cohort.csv")
    overall = cohort["label"].value_counts(normalize=True)
    for part, sub in cohort.groupby("dev_split"):
        diff = (sub["label"].value_counts(normalize=True) - overall).abs().max()
        assert diff < 0.06, f"{part} class proportions drift by {diff:.3f}"


def test_manifest_passed(synthetic_run):
    m = json.loads((synthetic_run / "split_manifest.json").read_text())
    assert m["leakage_checks"] == "PASSED"


# --------------------------- leakage guards fire ---------------------------
def test_overlap_is_detected():
    a = pd.DataFrame({"PTID": ["a", "b", "c", "a"], "partition": ["train", "train", "test", "val"]})
    with pytest.raises(AssertionError):
        assert_no_leakage(a, ["a", "b", "c"])


def test_missing_subject_is_detected():
    a = pd.DataFrame({"PTID": ["a", "b", "c"], "partition": ["train", "val", "test"]})
    with pytest.raises(AssertionError):
        assert_no_leakage(a, ["a", "b", "c", "d"])


def test_forbidden_features_detected():
    with pytest.raises(AssertionError):
        check_no_forbidden_features(["AGE", "MMSE_bl"], ["MMSE"])
    check_no_forbidden_features(["APOE4", "AGE", "SEX", "PTEDUCAT"], ["MMSE", "CDR", "ADAS", "^DX"])


def test_preprocessor_train_only():
    df = pd.DataFrame({"PTID": list("abcdef"), "APOE4": [0, 1, np.nan, 2, 0, 1],
                       "AGE": [70, 72, np.nan, 80, 65, 90], "SEX": [1, 0, 1, np.nan, 0, 1],
                       "PTEDUCAT": [16, 12, 18, 14, np.nan, 20]})
    train, test = df.iloc[:4], df.iloc[4:]
    pre = TabularPreprocessor(["APOE4", "AGE", "SEX", "PTEDUCAT"]).fit(train)
    pre.assert_not_fitted_on(test["PTID"])
    assert pre.fill_values["AGE"] == 72.0          # median of the training ages only
    X = pre.transform(test)
    assert X.shape == (2, 4) and not np.isnan(X).any()
    with pytest.raises(AssertionError):
        pre.assert_not_fitted_on(["a"])


# --------------------------- parsing helpers -------------------------------
def test_parse_ida_path(tmp_path):
    p = tmp_path / "ADNI/002_S_0295/MPRAGE/2006-04-18_08_20_30.0/I45108/" \
                   "ADNI_002_S_0295_MR_MPRAGE_br_raw_20060418082030123_S13408_I45108.nii"
    p.parent.mkdir(parents=True)
    p.touch()
    r = parse_adni_nifti_path(p, tmp_path)
    assert r["PTID"] == "002_S_0295" and r["image_id"] == 45108 and r["series_id"] == 13408
    assert r["image_description"] == "MPRAGE" and str(r["acq_date"].date()) == "2006-04-18"
    assert r["nifti_relpath"].startswith("ADNI/002_S_0295/")


def test_scan_selection_prefers_primary_and_window():
    idx = pd.DataFrame({
        "PTID": ["s1", "s1", "s1", "s2"],
        "image_id": [3, 2, 1, 9],
        "series_id": [0, 0, 0, 0],
        "image_description": ["MPRAGE", "MPRAGE_Repeat", "3-plane_localizer", "MPRAGE"],
        "acq_date": pd.to_datetime(["2010-01-05", "2010-01-05", "2010-01-05", "2012-01-01"]),
        "is_repeat": [False, True, False, False],
        "nifti_path": ["a", "b", "c", "d"], "nifti_relpath": ["a", "b", "c", "d"],
    })
    exam = pd.Series(pd.to_datetime(["2010-01-01", "2010-01-01"]), index=["s1", "s2"])
    sel, rej = select_baseline_scan(idx, exam, "(?:mp-?rage)", "(?:localizer)", 120)
    assert sel["PTID"].tolist() == ["s1"] and sel["image_id"].iloc[0] == 3
    assert len(rej) == 3


@pytest.mark.parametrize("raw,exp", [("1.5 Tesla MRI", "1.5T"), ("3 Tesla MRI", "3T"),
                                     ("3.0", "3T"), (np.nan, "unknown"), ("", "unknown")])
def test_field_strength(raw, exp):
    assert _parse_field_strength(raw) == exp
