"""Leak-free, subject-level (PTID) split generation and verification.

Two schemes are produced, both from ``StratifiedGroupKFold`` with ``groups=PTID``:

* **dev**: 70/15/15 train/val/test. The cohort is cut into ``R`` (default 20)
  stratified, grouped bins of ~5% each; 3 bins -> test, 3 -> val, 14 -> train.
  This gives exact 70/15/15 proportions while every bin stays stratified.
* **cv5**: 5 outer folds. Each subject is in the outer **test** set exactly
  once. Inside each fold's training pool, a grouped stratified inner
  **val** set (for early stopping) is carved out; the rest is **train**.

Every split is verified by :func:`assert_no_leakage`, which raises
``AssertionError`` on any overlap, gap or duplicate.
"""
from __future__ import annotations

import hashlib
import warnings
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PARTITIONS = ("train", "val", "test")


def make_strata(df: pd.DataFrame, columns: Iterable[str], min_count: int) -> pd.Series:
    """Build a composite stratification key, falling back gracefully.

    If any composite stratum has fewer than ``min_count`` subjects, the last
    column is dropped and the check repeats, down to the first column alone.
    """
    cols = list(columns)
    while cols:
        key = df[cols].astype(str).agg("|".join, axis=1)
        if key.value_counts().min() >= min_count or len(cols) == 1:
            if key.value_counts().min() < min_count:
                warnings.warn(f"Smallest stratum of {cols} has {key.value_counts().min()} "
                              f"subjects (< {min_count}); stratification will be approximate.")
            return key
        warnings.warn(f"Stratum too small for {cols}; dropping '{cols[-1]}' from stratification.")
        cols = cols[:-1]
    raise ValueError("No stratification columns given")


def _grouped_bins(strata: pd.Series, groups: pd.Series, n_bins: int, seed: int) -> np.ndarray:
    """Assign every row a bin id in ``[0, n_bins)`` with StratifiedGroupKFold."""
    sgkf = StratifiedGroupKFold(n_splits=n_bins, shuffle=True, random_state=seed)
    bins = np.full(len(strata), -1, dtype=int)
    for b, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(strata)), strata.values, groups.values)):
        bins[test_idx] = b
    assert (bins >= 0).all(), "Some rows were never assigned to a bin"
    return bins


def make_dev_split(
    df: pd.DataFrame,
    strata: pd.Series,
    group_col: str,
    fractions: dict[str, float],
    n_bins: int,
    seed: int,
) -> pd.Series:
    """Return a Series (index aligned to ``df``) of 'train'/'val'/'test'."""
    assert abs(sum(fractions.values()) - 1.0) < 1e-6, "dev fractions must sum to 1"
    n_test = round(fractions["test"] * n_bins)
    n_val = round(fractions["val"] * n_bins)
    for name, n in (("test", n_test), ("val", n_val)):
        assert abs(n / n_bins - fractions[name]) < 1e-6, (
            f"{name} fraction {fractions[name]} is not a multiple of 1/{n_bins}; "
            f"adjust splits.dev_resolution_bins")
    bins = _grouped_bins(strata, df[group_col], n_bins, seed)
    # Assign whole bins to partitions by class balance instead of random bin order.
    # This is exhaustive but only searches C(n_bins,n_test) * C(n_bins-n_test,n_val).
    if "label" in df:
        labels = sorted(df["label"].astype(str).unique())
        overall = df["label"].astype(str).value_counts(normalize=True).reindex(labels, fill_value=0).values
        bin_counts = np.vstack([
            df.loc[bins == b, "label"].astype(str).value_counts().reindex(labels, fill_value=0).values
            for b in range(n_bins)
        ])

        best_score = float("inf")
        test_bins: tuple[int, ...] = tuple(range(n_test))
        val_bins: tuple[int, ...] = tuple(range(n_test, n_test + n_val))
        bin_ids = tuple(range(n_bins))
        for test_candidate in combinations(bin_ids, n_test):
            test_set = set(test_candidate)
            remaining = tuple(b for b in bin_ids if b not in test_set)
            test_counts = bin_counts[list(test_candidate)].sum(axis=0)
            test_prop = test_counts / test_counts.sum()
            test_drift = np.abs(test_prop - overall).max()
            for val_candidate in combinations(remaining, n_val):
                val_set = set(val_candidate)
                val_counts = bin_counts[list(val_candidate)].sum(axis=0)
                val_prop = val_counts / val_counts.sum()
                train_ids = [b for b in bin_ids if b not in test_set and b not in val_set]
                train_counts = bin_counts[train_ids].sum(axis=0)
                train_prop = train_counts / train_counts.sum()
                score = test_drift + np.abs(val_prop - overall).max() + np.abs(train_prop - overall).max()
                if score < best_score:
                    best_score = score
                    test_bins = test_candidate
                    val_bins = val_candidate
    else:
        order = np.random.RandomState(seed).permutation(n_bins)
        test_bins = tuple(order[:n_test])
        val_bins = tuple(order[n_test:n_test + n_val])

    test_set, val_set = set(test_bins), set(val_bins)
    part = np.where(np.isin(bins, list(test_set)), "test",
                    np.where(np.isin(bins, list(val_set)), "val", "train"))
    return pd.Series(part, index=df.index, name="dev_split")


def make_cv_splits(
    df: pd.DataFrame,
    strata: pd.Series,
    group_col: str,
    n_folds: int,
    inner_val_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Return long-format CV assignments: columns ``[PTID, fold, partition]``."""
    groups = df[group_col]
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n_inner = max(2, round(1.0 / inner_val_fraction))
    rows: list[pd.DataFrame] = []
    for fold, (pool_idx, test_idx) in enumerate(outer.split(np.zeros(len(df)), strata.values, groups.values)):
        pool = df.iloc[pool_idx]
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 1000 + fold)
        _, val_rel = next(inner.split(np.zeros(len(pool)), strata.iloc[pool_idx].values, pool[group_col].values))
        val_idx = pool_idx[val_rel]
        train_idx = np.setdiff1d(pool_idx, val_idx)
        for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            rows.append(pd.DataFrame({group_col: df.iloc[idx][group_col].values,
                                      "fold": fold, "partition": name}))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------
def assert_no_leakage(assign: pd.DataFrame, all_ids: Iterable[str], group_col: str = "PTID",
                      scheme: str = "dev") -> None:
    """Prove zero subject leakage for one train/val/test assignment.

    Args:
        assign: rows of ``[group_col, partition]`` for ONE split (one fold).
        all_ids: every subject in the cohort.

    Raises:
        AssertionError: any PTID in two partitions, any PTID listed twice,
        any cohort PTID missing, or any unknown PTID present.
    """
    all_ids = set(all_ids)
    sets = {p: set(assign.loc[assign["partition"] == p, group_col]) for p in PARTITIONS}
    assert not assign[group_col].duplicated().any(), \
        f"[{scheme}] a {group_col} appears more than once within one split"
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        assert not overlap, f"[{scheme}] {group_col} leakage {a}∩{b}: {sorted(overlap)[:5]}"
    union = sets["train"] | sets["val"] | sets["test"]
    assert union == all_ids, (f"[{scheme}] split does not cover cohort exactly: "
                              f"missing={len(all_ids - union)}, extra={len(union - all_ids)}")
    for p in PARTITIONS:
        assert sets[p], f"[{scheme}] partition '{p}' is empty"


def assert_cv_valid(cv: pd.DataFrame, all_ids: Iterable[str], n_folds: int, group_col: str = "PTID") -> None:
    """Check every fold is leak-free and every subject is tested exactly once."""
    all_ids = set(all_ids)
    assert sorted(cv["fold"].unique()) == list(range(n_folds)), "unexpected fold ids"
    for fold, sub in cv.groupby("fold"):
        assert_no_leakage(sub, all_ids, group_col, scheme=f"cv fold {fold}")
    test_counts = cv[cv["partition"] == "test"][group_col].value_counts()
    assert set(test_counts.index) == all_ids, "some subjects are never in an outer test fold"
    assert (test_counts == 1).all(), "some subjects are in more than one outer test fold"


def ids_hash(ids: Iterable[str]) -> str:
    """Order-independent SHA-256 fingerprint of a set of IDs (for the manifest)."""
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()[:16]
