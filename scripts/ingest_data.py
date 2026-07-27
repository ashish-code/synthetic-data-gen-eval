"""Ingest the DataCo Supply Chain CSV: clean, type, split train/holdout.

Usage:
    python scripts/ingest_data.py [--source PATH] [--holdout-frac 0.2]

Writes data/processed/{train,holdout}.parquet + metadata.json.
The holdout is sacred: synthesizers never see it; it anchors TSTR and privacy attacks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Default expects the raw CSV under data/raw/. For the maintained, provenance-checked
# data path (Adult / Credit-Card Fraud / DataCo via HTTP + Kaggle), see benchmark/scripts/download_data.py.
DEFAULT_SOURCE = Path(
    os.environ.get("SYNDATA_DATACO_CSV", "data/raw/DataCoSupplyChainDataset.csv")
)
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "processed"

# Dropped columns, with reasons — keep this list honest and reviewable.
DROP_COLS = {
    "Customer Email": "masked (XXXXXXXXX) — no signal",
    "Customer Password": "masked — no signal",
    "Product Description": "entirely null in source",
    "Product Image": "URL string — no tabular signal",
    "Customer Fname": "direct identifier; synthesize via faker if needed",
    "Customer Lname": "direct identifier",
    "Customer Street": "direct identifier",
    "Order Zipcode": ">80% missing",
    "Product Status": "constant 0",
}
DATE_COLS = ["order date (DateOrders)", "shipping date (DateOrders)"]


def load_and_clean(source: Path) -> pd.DataFrame:
    df = pd.read_csv(source, encoding="latin-1")
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], format="%m/%d/%Y %H:%M", errors="coerce")
    # Category dtypes for low-cardinality object columns (speeds up every synthesizer)
    for c in df.select_dtypes(include="object").columns:
        if df[c].nunique() < 200:
            df[c] = df[c].astype("category")
    return df


def split(df: pd.DataFrame, holdout_frac: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    # Stratify on the classification target to keep TSTR comparable
    strat = df["Late_delivery_risk"].to_numpy()
    idx = np.arange(len(df))
    holdout_idx = []
    for v in np.unique(strat):
        cls = idx[strat == v]
        holdout_idx.append(rng.choice(cls, size=int(len(cls) * holdout_frac), replace=False))
    holdout_idx = np.concatenate(holdout_idx)
    mask = np.zeros(len(df), dtype=bool)
    mask[holdout_idx] = True
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    args = ap.parse_args()

    df = load_and_clean(args.source)
    train, holdout = split(df, args.holdout_frac)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT_DIR / "train.parquet", index=False)
    holdout.to_parquet(OUT_DIR / "holdout.parquet", index=False)
    meta = {
        "source": str(args.source),
        "n_total": len(df),
        "n_train": len(train),
        "n_holdout": len(holdout),
        "dropped_columns": DROP_COLS,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"train={len(train):,}  holdout={len(holdout):,}  cols={df.shape[1]} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
