"""Privacy: attack-based evidence first, distances second (with a health warning).

Position (defensible as of 2026):
- Anonymeter (singling-out, linkability, inference) = primary empirical evidence;
  it estimates attacker advantage vs a control attack on the holdout.
- DCR/NNDR are REPORTED because clients ask, but flagged: 'The DCR Delusion'
  (arXiv:2505.01524) and Ganev & De Cristofaro (IEEE S&P 2025) show they are
  not sufficient evidence of anonymity.
- Formal guarantees come only from DP training (mostlyai_argn_dp adapter);
  epsilon is recorded in the run config, not measured post hoc.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def anonymeter_attacks(synthetic: pd.DataFrame, real_train: pd.DataFrame,
                       real_holdout: pd.DataFrame, n_attacks: int = 500) -> dict[str, Any]:
    from anonymeter.evaluators import InferenceEvaluator, LinkabilityEvaluator, SinglingOutEvaluator

    out: dict[str, Any] = {}
    n = min(n_attacks, len(real_holdout))

    so = SinglingOutEvaluator(ori=real_train, syn=synthetic, control=real_holdout, n_attacks=n)
    try:
        so.evaluate(mode="univariate")
        out["singling_out_risk"] = float(so.risk().value)
    except RuntimeError as e:  # anonymeter raises when attacks can't be generated
        out["singling_out_risk"] = f"n/a ({e})"

    aux_cols = [c for c in real_train.columns if real_train[c].nunique() < 50][:6]
    if len(aux_cols) >= 2:
        k = len(aux_cols) // 2
        link = LinkabilityEvaluator(ori=real_train, syn=synthetic, control=real_holdout,
                                    n_attacks=n, aux_cols=(aux_cols[:k], aux_cols[k:]))
        link.evaluate()
        out["linkability_risk"] = float(link.risk().value)

    secret = "Late_delivery_risk" if "Late_delivery_risk" in real_train.columns else real_train.columns[-1]
    aux = [c for c in real_train.columns if c != secret][:10]
    inf = InferenceEvaluator(ori=real_train, syn=synthetic, control=real_holdout,
                             n_attacks=n, aux_cols=aux, secret=secret)
    inf.evaluate()
    out["inference_risk"] = float(inf.risk().value)
    out["_note"] = "risk in [0,1]: attacker advantage over control; <~0.1 generally acceptable"
    return out


def dcr_nndr(synthetic: pd.DataFrame, real_train: pd.DataFrame,
             real_holdout: pd.DataFrame, sample: int = 5000,
             random_state: int = 42) -> dict[str, Any]:
    """Distance to Closest Record / Nearest-Neighbor Distance Ratio, synthetic vs
    train compared against holdout vs train (the honest baseline).

    NOT a privacy guarantee — memorization can hide in subspaces distances miss.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = np.random.default_rng(random_state)

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].astype("int64")
            elif isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(object)  # plain fillna-able strings
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(0)
        obj_cols = df.columns.difference(num_cols)
        df[obj_cols] = df[obj_cols].fillna("__missing__")
        return df

    train, syn, hold = (prep(d).sample(n=min(sample, len(d)), random_state=random_state)
                        for d in (real_train, synthetic, real_holdout))
    num = train.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in train.columns if c not in num]
    ct = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=50, sparse_output=True), cat),
    ])
    Xtr = ct.fit_transform(train)
    nn = NearestNeighbors(n_neighbors=2).fit(Xtr)

    def stats(df: pd.DataFrame) -> dict[str, float]:
        d, _ = nn.kneighbors(ct.transform(df))
        dcr = d[:, 0]
        nndr = d[:, 0] / np.maximum(d[:, 1], 1e-12)
        return {"dcr_p5": float(np.percentile(dcr, 5)), "dcr_median": float(np.median(dcr)),
                "nndr_median": float(np.median(nndr))}

    return {
        "synthetic_vs_train": stats(syn),
        "holdout_vs_train_baseline": stats(hold),
        "_warning": "Distances are descriptive only — see arXiv:2505.01524. "
                    "Synthetic DCR below the holdout baseline suggests memorization; "
                    "matching it does NOT prove privacy.",
    }
