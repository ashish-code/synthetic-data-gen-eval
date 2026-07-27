"""Utility: TSTR (train-synthetic, test-real) vs TRTR ceiling.

The single most decision-relevant metric for ML-augmentation use cases:
if a LightGBM trained on synthetic data scores close to one trained on real
data — evaluated on the SAME untouched real holdout — the synthetic data
carries the signal that matters.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score


def _prep(df: pd.DataFrame, target: str, feature_cols: list[str] | None = None):
    df = df.copy()
    for c in df.select_dtypes(include="datetime64[ns]").columns:
        df[c] = df[c].astype("int64")
    # "string" included: mostlyai SDK returns pandas StringDtype, which
    # select_dtypes("object") does NOT match — LightGBM then rejects the frame.
    for c in df.select_dtypes(include=["category", "object", "string"]).columns:
        df[c] = df[c].astype("category")
    y = df[target]
    X = df.drop(columns=[target])
    if feature_cols is not None:
        X = X[feature_cols]
    return X, y


def _encode_labels(y: pd.Series, classes: list) -> pd.Series:
    """Map string/categorical labels to fixed integer codes (sorted class order,
    so the positive class of e.g. '<=50K'/'>50K' is stable across frames)."""
    if pd.api.types.is_numeric_dtype(y) and not isinstance(y.dtype, pd.CategoricalDtype):
        return y
    return y.astype(str).map({c: i for i, c in enumerate(classes)})


def tstr(synthetic: pd.DataFrame, real_train: pd.DataFrame, real_holdout: pd.DataFrame,
         target: str, kind: str = "classification", random_state: int = 42) -> dict[str, Any]:
    import lightgbm as lgb

    common = [c for c in real_train.columns if c != target]
    results: dict[str, Any] = {"target": target, "kind": kind}
    # class order comes from REAL data only (synthetic may miss or invent labels)
    classes = sorted(real_train[target].dropna().astype(str).unique().tolist())

    for label, train_df in (("tstr", synthetic), ("trtr", real_train)):
        X_tr, y_tr = _prep(train_df, target, common)
        X_te, y_te = _prep(real_holdout, target, common)
        if kind == "classification":
            y_tr, y_te = _encode_labels(y_tr, classes), _encode_labels(y_te, classes)
            keep = y_tr.notna()          # drop rows whose label real data never had
            X_tr, y_tr = X_tr[keep], y_tr[keep]
        # Align categorical levels between train and test
        for c in X_tr.select_dtypes(include="category").columns:
            cats = X_tr[c].cat.categories.union(X_te[c].astype("category").cat.categories)
            X_tr[c] = X_tr[c].cat.set_categories(cats)
            X_te[c] = X_te[c].astype("category").cat.set_categories(cats)

        if kind == "classification":
            model = lgb.LGBMClassifier(n_estimators=300, random_state=random_state, verbosity=-1)
            model.fit(X_tr, y_tr.astype(int))
            score = float(roc_auc_score(y_te.astype(int), model.predict_proba(X_te)[:, 1]))
            results[f"{label}_auc"] = score
        else:
            model = lgb.LGBMRegressor(n_estimators=300, random_state=random_state, verbosity=-1)
            model.fit(X_tr, y_tr.astype(float))
            score = float(np.sqrt(mean_squared_error(y_te.astype(float), model.predict(X_te))))
            results[f"{label}_rmse"] = score

    if kind == "classification":
        results["utility_retention"] = results["tstr_auc"] / results["trtr_auc"]
    else:
        results["utility_retention"] = results["trtr_rmse"] / max(results["tstr_rmse"], 1e-9)
    return results
