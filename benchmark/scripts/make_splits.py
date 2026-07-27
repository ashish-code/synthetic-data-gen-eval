#!/usr/bin/env python3
"""
make_splits.py — deterministic, stratified train/holdout splits for Phase 1.

Why this exists: every tool must be trained on the *same* rows and evaluated
against the *same* unseen holdout, or the comparison is meaningless. This script
is the one place that decides splits; it is fully reproducible (fixed seed,
numpy-only stratification — no sklearn dependency) and it records a manifest so
any run can be traced back to an exact split.

For each dataset in catalog.yaml it:
  1. loads the raw file(s) per the catalog `read` spec,
  2. drops leakage / identifier columns (catalog `drop`),
  3. stratified-splits on the target into train / holdout,
  4. writes data/splits/<id>/{train,holdout}.parquet  (+ .csv fallback),
  5. writes data/splits/<id>/manifest.json (rows, class balance, seed, hashes).

Usage:
    python scripts/make_splits.py                # all datasets
    python scripts/make_splits.py adult fraud    # subset
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BENCH = Path(__file__).resolve().parents[1]
DATA = BENCH / "data"
CATALOG = DATA / "catalog.yaml"
SPLITS = DATA / "splits"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(ds_id: str, spec: dict) -> pd.DataFrame:
    read = spec.get("read", {}) or {}
    files = [DATA / f["dest"] for f in spec["download"]["files"]]
    na = read.get("na_values") or None

    if ds_id == "adult":
        cols = spec["columns"]
        frames = []
        for i, fp in enumerate(files):
            skip = read.get("skiprows_test", 0) if fp.name.endswith(".test") else 0
            df = pd.read_csv(fp, header=None, names=cols, na_values=na,
                             skipinitialspace=True, skiprows=skip)
            frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        # adult.test labels carry a trailing '.', e.g. '>50K.' -> '>50K'
        df["income"] = df["income"].astype(str).str.rstrip(".").str.strip()
        return df

    # generic single-file CSV (fraud, dataco)
    fp = files[0]
    return pd.read_csv(
        fp,
        header=read.get("header", 0),
        na_values=na,
        encoding=read.get("encoding", "utf-8"),
        low_memory=False,
    )


def prepare(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    drop = [c for c in (spec.get("drop") or []) if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
    target = spec["target"]
    if target not in df.columns:
        raise KeyError(f"target '{target}' not in columns: {list(df.columns)[:12]}…")
    # drop rows with a missing target (can't stratify on NaN)
    df = df[df[target].notna()].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Stratified split (numpy only, deterministic)
# --------------------------------------------------------------------------- #
def stratified_split(df: pd.DataFrame, target: str, holdout_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    holdout_idx: list[int] = []
    for _, grp in df.groupby(target, sort=True):
        idx = grp.index.to_numpy()
        idx = rng.permutation(idx)                      # deterministic shuffle
        n_hold = int(round(len(idx) * holdout_frac))
        holdout_idx.extend(idx[:n_hold].tolist())
    hold_mask = df.index.isin(holdout_idx)
    train = df.loc[~hold_mask].reset_index(drop=True)
    holdout = df.loc[hold_mask].reset_index(drop=True)
    return train, holdout


def class_balance(s: pd.Series) -> dict:
    vc = s.value_counts(dropna=False)
    total = int(vc.sum())
    return {str(k): {"n": int(v), "frac": round(v / total, 6)} for k, v in vc.items()}


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(BENCH))
    except ValueError:
        return str(p)


def write_table(df: pd.DataFrame, path_noext: Path) -> str:
    """Write parquet if an engine is available, else csv.gz. Returns the path written."""
    try:
        p = path_noext.with_suffix(".parquet")
        df.to_parquet(p, index=False)
        return _rel(p)
    except Exception as e:                              # pyarrow/fastparquet missing
        p = path_noext.with_suffix(".csv.gz")
        df.to_csv(p, index=False, compression="gzip")
        print(f"    (parquet unavailable: {type(e).__name__}; wrote {p.name} instead)")
        return _rel(p)


def df_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(df, index=False).values.tobytes()
    ).hexdigest()[:16]


# --------------------------------------------------------------------------- #
def process(ds_id: str, spec: dict, split_cfg: dict) -> None:
    print(f"\n[{ds_id}] {spec.get('name', ds_id)}")
    target = spec["target"]
    seed = split_cfg["seed"]
    frac = split_cfg["holdout_frac"]

    df = prepare(load_raw(ds_id, spec), spec)
    train, holdout = stratified_split(df, target, frac, seed)

    out = SPLITS / ds_id
    out.mkdir(parents=True, exist_ok=True)
    train_path = write_table(train, out / "train")
    hold_path = write_table(holdout, out / "holdout")

    manifest = {
        "dataset": ds_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "holdout_frac": frac,
        "target": target,
        "positive_class": spec.get("positive_class"),
        "n_total": int(len(df)),
        "n_train": int(len(train)),
        "n_holdout": int(len(holdout)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "class_balance_train": class_balance(train[target]),
        "class_balance_holdout": class_balance(holdout[target]),
        "train_hash": df_hash(train),
        "holdout_hash": df_hash(holdout),
        "train_file": train_path,
        "holdout_file": hold_path,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"    train {len(train):,} · holdout {len(holdout):,} · cols {df.shape[1]} "
          f"· pos(train)={manifest['class_balance_train'].get(str(spec.get('positive_class')), {}).get('frac')}")
    print(f"    -> {out.relative_to(BENCH)}/  (train, holdout, manifest.json)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("datasets", nargs="*", help="dataset ids (default: all)")
    args = ap.parse_args()

    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    split_cfg = catalog["split"]
    all_ds = catalog["datasets"]
    for ds_id in (args.datasets or list(all_ds)):
        if ds_id not in all_ds:
            print(f"skip unknown dataset '{ds_id}'")
            continue
        process(ds_id, all_ds[ds_id], split_cfg)
    print("\nDone.")


if __name__ == "__main__":
    main()
