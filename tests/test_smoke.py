"""Smoke tests on a tiny synthetic frame — no heavy SDKs required.

Run: pytest tests/ -q
Heavier integration tests (SDV/MOSTLY fit on 1k rows) are marked slow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def tiny_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame({
        "Type": pd.Categorical(rng.choice(["DEBIT", "CASH", "TRANSFER"], n)),
        "Sales": rng.gamma(2.0, 150.0, n),
        "Late_delivery_risk": rng.integers(0, 2, n),
        "order_date": pd.to_datetime("2018-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
    })


def test_registry_builds_all():
    from syndata.registry import REGISTRY, build

    for name in REGISTRY:
        params = {"target": "Late_delivery_risk"} if name == "smote_baseline" else {}
        synth = build(name, **params)
        avail = synth.availability()
        assert isinstance(avail.ok, bool)


def test_independent_baseline_roundtrip(tiny_df):
    from syndata.registry import build

    synth = build("independent_baseline")
    synth.fit(tiny_df)
    out = synth.sample(100)
    assert list(out.columns) == list(tiny_df.columns)
    assert len(out) == 100


def test_tstr_runs(tiny_df):
    from syndata.evaluation.utility import tstr

    res = tstr(tiny_df.sample(200, random_state=1), tiny_df.iloc[:300], tiny_df.iloc[300:],
               target="Late_delivery_risk", kind="classification")
    assert 0 <= res["tstr_auc"] <= 1
    assert "utility_retention" in res


@pytest.mark.slow
def test_sdv_gaussian_copula_end_to_end(tiny_df):
    from syndata.registry import build

    synth = build("sdv_gaussian_copula")
    if not synth.availability().ok:
        pytest.skip("sdv not installed")
    synth.fit(tiny_df)
    out = synth.sample(50)
    assert len(out) == 50
