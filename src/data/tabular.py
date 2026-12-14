"""Train-split-only tabular preprocessing (anti-leakage rule 3).

``prepare_metadata.py`` deliberately stores **raw** tabular values with NaNs
left in. Imputation and scaling statistics come from the *training partition
of the current split/fold* only, through :class:`TabularPreprocessor`, which is
used by the Stage 4 training loop and the tabular baselines.

Imputation policy:
    * continuous (AGE, PTEDUCAT) -> training median
    * categorical (SEX, APOE4)   -> training mode
Then a ``StandardScaler`` is fit on the imputed training rows.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.splits import ids_hash

CONTINUOUS = {"AGE", "PTEDUCAT"}
CATEGORICAL = {"SEX", "APOE4"}


class TabularPreprocessor:
    """Median/mode imputer + StandardScaler that remembers which subjects it saw.

    Example:
        >>> pre = TabularPreprocessor(["APOE4", "AGE", "SEX", "PTEDUCAT"])
        >>> pre.fit(cohort[cohort.PTID.isin(train_ids)])
        >>> pre.assert_not_fitted_on(test_ids)          # leakage guard
        >>> X_test = pre.transform(cohort[cohort.PTID.isin(test_ids)])
    """

    def __init__(self, features: Sequence[str], id_col: str = "PTID") -> None:
        unknown = set(features) - CONTINUOUS - CATEGORICAL
        assert not unknown, f"Unsupported tabular features: {unknown}"
        self.features = list(features)
        self.id_col = id_col
        self.fill_values: dict[str, float] = {}
        self.scaler = StandardScaler()
        self.fitted_ids: frozenset[str] = frozenset()

    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "TabularPreprocessor":
        """Fit imputation values and the scaler on TRAINING rows only."""
        assert len(train_df) > 0, "empty training frame"
        X = train_df[self.features].apply(pd.to_numeric, errors="coerce")
        for f in self.features:
            col = X[f].dropna()
            assert len(col) > 0, f"feature {f} is entirely missing in the training split"
            self.fill_values[f] = float(col.median()) if f in CONTINUOUS else float(col.mode().iloc[0])
        self.scaler.fit(X.fillna(self.fill_values).to_numpy(dtype=np.float64))
        self.fitted_ids = frozenset(train_df[self.id_col].astype(str))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Impute with training statistics and standardize. Returns float32."""
        assert self.fill_values, "call fit() first"
        X = df[self.features].apply(pd.to_numeric, errors="coerce").fillna(self.fill_values)
        return self.scaler.transform(X.to_numpy(dtype=np.float64)).astype(np.float32)

    # ------------------------------------------------------------------
    def assert_not_fitted_on(self, ids: Iterable[str]) -> None:
        """Raise if any of ``ids`` (val/test subjects) contributed to the fit."""
        overlap = self.fitted_ids & set(map(str, ids))
        assert not overlap, f"Preprocessor was fit on held-out subjects: {sorted(overlap)[:5]}"

    def to_json(self, path: str | Path) -> None:
        """Persist the fitted statistics (for reproducibility / Kaggle)."""
        payload = {
            "features": self.features,
            "fill_values": self.fill_values,
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "n_fit_subjects": len(self.fitted_ids),
            "fit_ids_hash": ids_hash(self.fitted_ids),
        }
        Path(path).write_text(json.dumps(payload, indent=2))
