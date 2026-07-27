"""Cheap baselines every bake-off needs.

SMOTE: interpolation in feature space. Not a generative model, no privacy story
whatsoever (synthetic points lie on segments between real points) — but SOTA
papers keep finding tuned SMOTE competitive on downstream *utility*. If a deep
model can't beat this on TSTR, it isn't earning its compute.

IndependentSampler: samples each column independently from its empirical
marginal. Destroys all correlations by construction — the fidelity floor.
Any synthesizer scoring near this on pair-trends is broken.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class IndependentSampler(BaseSynthesizer):
    @classmethod
    def availability(cls) -> Availability:
        return Availability(True)

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="independent_baseline", tool="syndata", method_family="marginal resampling",
            license="internal",
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        self._train = train_df

    def sample(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.params.get("random_state", 42))
        out = {}
        for c in self._train.columns:
            out[c] = self._train[c].sample(n=n, replace=True, random_state=int(rng.integers(2**31))).to_numpy()
        return pd.DataFrame(out)


class SMOTEBaseline(BaseSynthesizer):
    """SMOTE-NC over mixed numeric/categorical features, oversampling to n rows.

    Datetimes are converted to int64 ns and back. Rows are interpolated within
    the class given by `target`.
    """

    @classmethod
    def availability(cls) -> Availability:
        return check_import("imblearn")

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="smote_baseline", tool="imbalanced-learn", method_family="interpolation (SMOTE-NC)",
            license="MIT",
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        self._train = train_df
        self._target = self.params["target"]

    def sample(self, n: int) -> pd.DataFrame:
        from imblearn.over_sampling import SMOTE, SMOTENC

        # SMOTE-NC memory scales with (rows interpolated) x (one-hot dims); this
        # table one-hots to ~2.9k dims (Order City etc.). Cap the interpolation
        # base AND generate in batches to bound peak memory. It's a baseline.
        rs = int(self.params.get("random_state", 42))
        k_neighbors = int(self.params.get("k_neighbors", 5))
        max_rows = int(self.params.get("max_rows", 15000))
        batch = int(self.params.get("batch_rows", 10000))
        df = self._train
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=rs)
        df = df.copy()
        dt_cols = list(df.select_dtypes(include="datetime64[ns]").columns)
        for c in dt_cols:
            df[c] = df[c].astype("int64")
        # Encode categoricals as codes; remember mappings
        cat_cols = [c for c in df.columns if str(df[c].dtype) in ("category", "object")]
        cats = {c: df[c].astype("category").cat.categories for c in cat_cols}
        for c in cat_cols:
            df[c] = df[c].astype("category").cat.codes
        df = df.fillna(df.median(numeric_only=True))
        # an all-NaN numeric column has a NaN median — zero-fill whatever remains
        df = df.fillna(0)

        y = df[self._target]
        X = df.drop(columns=[self._target])
        cat_idx = [X.columns.get_loc(c) for c in cat_cols if c != self._target]
        counts = y.value_counts()

        pieces, remaining, seed = [], n, rs
        while remaining > 0:
            b = min(batch, remaining)
            # Oversample every class proportionally so total ≈ len + b, keep new rows
            strategy = {k: int(v * (1 + b / len(df))) for k, v in counts.items()}
            # SMOTE-NC refuses all-numeric tables (e.g. creditcard_fraud) — use plain SMOTE
            if cat_idx:
                sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=strategy,
                             k_neighbors=k_neighbors, random_state=seed)
            else:
                sm = SMOTE(sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed)
            Xr, yr = sm.fit_resample(X, y)
            new = pd.concat([Xr, yr], axis=1).iloc[len(df):].head(b)
            if new.empty:
                break
            pieces.append(new)
            remaining -= len(new)
            seed += 1
        new = pd.concat(pieces, ignore_index=True)

        # Decode
        for c in cat_cols:
            if c in new.columns:
                codes = new[c].round().astype(int).clip(0, len(cats[c]) - 1)
                new[c] = pd.Categorical.from_codes(codes, categories=cats[c])
        for c in dt_cols:
            new[c] = pd.to_datetime(new[c].astype("int64"))
        return new[self._train.columns]
