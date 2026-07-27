#!/usr/bin/env python3
"""
score_runs.py — Phase 1 step 5a: score completed runs into results/registry.parquet.

For every runs/<run_id>/ with manifest status=ok that is not yet in the registry,
compute four metric families and APPEND long-format rows:

    (dataset, tool, seed, variant, metric_family, metric_name, value, run_id, scored_utc)

Families:
  fidelity   — sdmetrics column shapes / pair trends / overall, mostlyai-qa accuracy,
               discriminator AUC (LightGBM real-vs-synthetic; 0.5 = indistinguishable)
  utility    — TSTR vs TRTR (AUC on the real holdout) + gap + retention
  privacy    — DCR / NNDR (vs holdout baseline), exact-match count/fraction,
               distance-based membership-inference AUC, DP epsilon if configured
  compliance — business-rule pass rates on synthetic rows (rules in catalog.yaml)
  cost       — fit/sample wall-clock + peak RSS from the run manifest

The registry is append-only; the report dedupes on (run_id, variant, metric_name)
keeping the latest scored_utc. Re-score a run with --force.

Usage:
    python scripts/score_runs.py                 # score all unscored ok-runs
    python scripts/score_runs.py adult__sdv_ctgan__s42 [...]   # specific run(s)
    python scripts/score_runs.py --force adult__sdv_ctgan__s42
"""
from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BENCH = Path(__file__).resolve().parents[1]
RUNS = BENCH / "runs"
RESULTS = BENCH / "results"
REGISTRY = RESULTS / "registry.parquet"
CATALOG = BENCH / "data" / "catalog.yaml"

FIDELITY_CAP = 75_000   # rows per frame for sdmetrics/mostlyai-qa (time bound)
DISC_CAP = 20_000       # rows per side for the discriminator
MIA_CAP = 5_000         # member/non-member sample for membership inference


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _cap(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    return df.sample(n=n, random_state=seed) if len(df) > n else df


def _featurize(dfs: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Consistent ML-ready encoding across frames (for discriminator / MIA)."""
    out = []
    for df in dfs:
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].astype("int64")
            elif not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].astype("category")
        out.append(df)
    # unify category levels
    for c in out[0].columns:
        if str(out[0][c].dtype) == "category":
            cats = out[0][c].cat.categories
            for df in out[1:]:
                cats = cats.union(df[c].astype("category").cat.categories)
            for df in out:
                df[c] = df[c].astype("category").cat.set_categories(cats)
    return out


def discriminator_auc(real: pd.DataFrame, synthetic: pd.DataFrame, seed: int = 42) -> float:
    """Can LightGBM tell real from synthetic? 0.5 = indistinguishable, 1.0 = trivially fake."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    r, s = _featurize([_cap(real, DISC_CAP, seed), _cap(synthetic, DISC_CAP, seed)])
    X = pd.concat([r, s], ignore_index=True)
    y = np.r_[np.ones(len(r)), np.zeros(len(s))]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    m = lgb.LGBMClassifier(n_estimators=200, random_state=seed, verbosity=-1)
    m.fit(Xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))


def exact_matches(synthetic: pd.DataFrame, train: pd.DataFrame) -> tuple[int, float]:
    """Synthetic rows that exactly replicate a training row (copy detector)."""
    cols = [c for c in synthetic.columns if c in train.columns]
    syn = synthetic[cols].astype(str)
    tr = train[cols].astype(str).drop_duplicates()
    merged = syn.merge(tr, on=cols, how="inner")
    return len(merged), round(len(merged) / max(len(syn), 1), 6)


def membership_inference_auc(synthetic: pd.DataFrame, train: pd.DataFrame,
                             holdout: pd.DataFrame, seed: int = 42) -> float:
    """Distance-based MIA: members (train) should sit closer to synthetic data
    than non-members (holdout) if the model memorized. AUC 0.5 = safe."""
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    mem = _cap(train, MIA_CAP, seed).copy()
    non = _cap(holdout, MIA_CAP, seed).copy()
    syn = _cap(synthetic, 4 * MIA_CAP, seed).copy()

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].astype("int64")
            elif isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(object)
        num = df.select_dtypes(include=np.number).columns
        df[num] = df[num].fillna(0)
        rest = df.columns.difference(num)
        df[rest] = df[rest].fillna("__missing__")
        return df

    mem, non, syn = prep(mem), prep(non), prep(syn)
    num = mem.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in mem.columns if c not in num]
    ct = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=50,
                              sparse_output=True), cat),
    ])
    ct.fit(pd.concat([mem, non], ignore_index=True))
    nn = NearestNeighbors(n_neighbors=1).fit(ct.transform(syn))
    d_mem, _ = nn.kneighbors(ct.transform(mem))
    d_non, _ = nn.kneighbors(ct.transform(non))
    scores = np.r_[-d_mem[:, 0], -d_non[:, 0]]        # closer -> higher member score
    labels = np.r_[np.ones(len(mem)), np.zeros(len(non))]
    return float(roc_auc_score(labels, scores))


def rebalancing_vignette(synthetic: pd.DataFrame, train: pd.DataFrame,
                         holdout: pd.DataFrame, target: str, positive,
                         seed: int = 42) -> dict[str, float]:
    """The fraud story: does augmenting real training data with synthetic
    minority rows lift minority-class recall on the real holdout?"""
    import lightgbm as lgb
    from sklearn.metrics import precision_score, recall_score

    syn_pos = synthetic[synthetic[target] == positive]
    out = {"synthetic_minority_count": float(len(syn_pos))}
    if len(syn_pos) == 0:
        return out          # model failed to generate any minority rows — itself a finding

    n_pos = int((train[target] == positive).sum())
    n_neg = len(train) - n_pos
    aug = pd.concat([train, syn_pos.sample(n=max(n_neg - n_pos, 0),
                                           replace=len(syn_pos) < (n_neg - n_pos),
                                           random_state=seed)], ignore_index=True)

    y_te = (holdout[target] == positive).astype(int)
    for label, tr in (("real_only", train), ("augmented", aug)):
        X, Xte = _featurize([tr.drop(columns=[target]), holdout.drop(columns=[target])])
        y = (tr[target] == positive).astype(int)
        m = lgb.LGBMClassifier(n_estimators=300, random_state=seed, verbosity=-1)
        m.fit(X, y)
        pred = m.predict(Xte)
        out[f"minority_recall_{label}"] = float(recall_score(y_te, pred, zero_division=0))
        out[f"minority_precision_{label}"] = float(precision_score(y_te, pred, zero_division=0))
    out["minority_recall_lift"] = out["minority_recall_augmented"] - out["minority_recall_real_only"]
    return out


def compliance_rates(synthetic: pd.DataFrame, rules: list[dict]) -> dict[str, float]:
    """Business-rule pass rates. Rules are pandas-eval expressions (python engine
    supports backticked columns, chained comparisons, and `in`)."""
    out: dict[str, float] = {}
    all_pass = pd.Series(True, index=synthetic.index)
    for rule in rules:
        try:
            ok = synthetic.eval(rule["expr"], engine="python")
            ok = pd.Series(ok, index=synthetic.index).fillna(False).astype(bool)
            out[f"rule_{rule['id']}"] = round(float(ok.mean()), 6)
            all_pass &= ok
        except Exception as e:
            out[f"rule_{rule['id']}"] = float("nan")
            print(f"    rule {rule['id']} failed to evaluate: {e}")
    out["all_rules"] = round(float(all_pass.mean()), 6)
    return out


# --------------------------------------------------------------------------- #
# scoring one run
# --------------------------------------------------------------------------- #
def harmonize_dates(train: pd.DataFrame, *others: pd.DataFrame) -> None:
    """Parse date-like OBJECT columns to datetime64 in every frame, in place.

    The splits keep raw CSV strings ('1/31/2018 22:56'); some SDKs (mostlyai)
    return real datetimes. Without harmonization the featurizations diverge
    (categorical vs numeric) — TSTR crashes and the discriminator separates on
    a dtype artifact. Parsing in ALL frames keeps the protocol identical for
    every tool. Detection: >90% of a 200-row sample parses as a date."""
    for c in train.columns:
        if train[c].dtype != object:
            continue
        sample = train[c].dropna().astype(str).head(200)
        if len(sample) == 0:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() <= 0.9:
            continue
        for f in (train, *others):
            if c in f.columns and not pd.api.types.is_datetime64_any_dtype(f[c]):
                f[c] = pd.to_datetime(f[c].astype(str), errors="coerce", format="mixed")


def score_run(run_dir: Path, catalog: dict) -> list[dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    ds_id, tool, seed = manifest["dataset"], manifest["tool"], manifest["seed"]
    target = manifest["utility_target"]
    spec = catalog["datasets"][ds_id]

    split_dir = BENCH / "data" / "splits" / ds_id
    train = pd.read_parquet(split_dir / "train.parquet")
    holdout = pd.read_parquet(split_dir / "holdout.parquet")
    harmonize_dates(train, holdout)   # synthetic follows via _align_schema

    from syndata.cli import _align_schema
    from syndata.evaluation import fidelity as F
    from syndata.evaluation import privacy as P
    from syndata.evaluation import utility as U

    rows: list[dict] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def add(family: str, name: str, value, variant: str = "natural") -> None:
        if value is None:
            return
        rows.append({"dataset": ds_id, "tool": tool, "seed": seed, "variant": variant,
                     "metric_family": family, "metric_name": name,
                     "value": float(value), "run_id": manifest["run_id"],
                     "scored_utc": now})

    variants = {"natural": run_dir / "synthetic" / "synthetic.parquet"}
    bal = run_dir / "synthetic" / "synthetic_balanced.parquet"
    if bal.exists():
        variants["balanced"] = bal

    for variant, path in variants.items():
        synthetic = _align_schema(pd.read_parquet(path), train)
        print(f"  [{manifest['run_id']}] variant={variant} n={len(synthetic):,}")

        # --- utility (both variants: the balanced variant IS the rebalancing story)
        t = U.tstr(synthetic, train, holdout, target=target, kind="classification", random_state=seed)
        add("utility", "tstr_auc", t["tstr_auc"], variant)
        add("utility", "trtr_auc", t["trtr_auc"], variant)
        add("utility", "tstr_gap", t["trtr_auc"] - t["tstr_auc"], variant)
        add("utility", "utility_retention", t["utility_retention"], variant)

        if variant != "natural":     # fidelity/privacy only meaningful on natural draws
            continue

        # --- fidelity
        ftr, fsy, fho = (_cap(d, FIDELITY_CAP, seed) for d in (train, synthetic, holdout))
        try:
            q = F.sdmetrics_quality(ftr, fsy)
            add("fidelity", "sdm_overall", q["overall_score"])
            add("fidelity", "sdm_column_shapes", q["column_shapes"])       # mean 1-KS / 1-TVD
            add("fidelity", "sdm_pair_trends", q["column_pair_trends"])
            add("fidelity", "correlation_delta", 1.0 - q["column_pair_trends"])
        except Exception:
            print(f"    sdmetrics failed:\n{traceback.format_exc()}")
        try:
            m = F.mostlyai_qa_report(ftr, fsy, fho)
            add("fidelity", "mqa_accuracy_overall", m.get("accuracy_overall"))
            add("fidelity", "mqa_accuracy_univariate", m.get("accuracy_univariate"))
            add("fidelity", "mqa_accuracy_bivariate", m.get("accuracy_bivariate"))
        except Exception:
            print(f"    mostlyai-qa failed:\n{traceback.format_exc()}")
        try:
            add("fidelity", "discriminator_auc", discriminator_auc(holdout, synthetic, seed))
        except Exception:
            print(f"    discriminator failed:\n{traceback.format_exc()}")

        # --- privacy
        try:
            d = P.dcr_nndr(synthetic, train, holdout, random_state=seed)
            add("privacy", "dcr_p5_synthetic", d["synthetic_vs_train"]["dcr_p5"])
            add("privacy", "dcr_p5_holdout_baseline", d["holdout_vs_train_baseline"]["dcr_p5"])
            add("privacy", "dcr_median_synthetic", d["synthetic_vs_train"]["dcr_median"])
            add("privacy", "dcr_median_holdout_baseline", d["holdout_vs_train_baseline"]["dcr_median"])
            add("privacy", "nndr_median_synthetic", d["synthetic_vs_train"]["nndr_median"])
            add("privacy", "nndr_median_holdout_baseline", d["holdout_vs_train_baseline"]["nndr_median"])
        except Exception:
            print(f"    dcr_nndr failed:\n{traceback.format_exc()}")
        try:
            n_exact, frac_exact = exact_matches(synthetic, train)
            add("privacy", "exact_match_count", n_exact)
            add("privacy", "exact_match_fraction", frac_exact)
            # honest baseline: real holdout rows that also exactly match a train row
            # (low-cardinality data duplicates naturally — synthetic ≈ baseline is fine,
            #  synthetic ≫ baseline is memorization)
            _, frac_base = exact_matches(holdout, train)
            add("privacy", "exact_match_fraction_holdout_baseline", frac_base)
        except Exception:
            print(f"    exact_matches failed:\n{traceback.format_exc()}")
        try:
            add("privacy", "mia_auc", membership_inference_auc(synthetic, train, holdout, seed))
        except Exception:
            print(f"    mia failed:\n{traceback.format_exc()}")
        if manifest.get("params", {}).get("differential_privacy"):
            add("privacy", "dp_epsilon", manifest["params"].get("dp_epsilon"))

        # --- rebalancing vignette (imbalanced datasets: the fraud story)
        if ds_id == "creditcard_fraud":
            try:
                v = rebalancing_vignette(synthetic, train, holdout, target,
                                         spec.get("positive_class"), seed)
                for name, val in v.items():
                    add("utility", name, val)
            except Exception:
                print(f"    vignette failed:\n{traceback.format_exc()}")

        # --- compliance (datasets that declare business rules)
        rules = spec.get("business_rules") or []
        if rules:
            for name, rate in compliance_rates(synthetic, rules).items():
                add("compliance", name, rate)

        # --- cost (from manifest)
        tm = manifest.get("timings", {})
        add("cost", "fit_s", tm.get("fit_s"))
        add("cost", "sample_s", tm.get("sample_s"))
        add("cost", "peak_mem_mb", tm.get("peak_mem_mb"))
        add("cost", "n_train_fit", manifest.get("n_train_fit"))

    return rows


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="*", help="run_ids to score (default: all unscored ok-runs)")
    ap.add_argument("--force", action="store_true", help="re-score even if already in registry")
    args = ap.parse_args()

    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)
    registry = pd.read_parquet(REGISTRY) if REGISTRY.exists() else pd.DataFrame()
    scored_ids = set(registry["run_id"].unique()) if len(registry) else set()

    run_dirs = ([RUNS / r for r in args.runs] if args.runs
                else sorted(p.parent for p in RUNS.glob("*/manifest.json")))
    new_rows: list[dict] = []
    for rd in run_dirs:
        mf = rd / "manifest.json"
        if not mf.exists():
            print(f"[skip] {rd.name}: no manifest")
            continue
        manifest = json.loads(mf.read_text(encoding="utf-8"))
        if manifest.get("status") != "ok":
            print(f"[skip] {rd.name}: status={manifest.get('status')}")
            continue
        if manifest["run_id"] in scored_ids and not args.force:
            print(f"[skip] {rd.name}: already scored")
            continue
        print(f"[score] {rd.name}")
        try:
            new_rows.extend(score_run(rd, catalog))
        except Exception:
            print(f"[error] {rd.name}:\n{traceback.format_exc()}")

    if not new_rows:
        print("nothing new to score")
        return
    registry = pd.concat([registry, pd.DataFrame(new_rows)], ignore_index=True)
    registry.to_parquet(REGISTRY, index=False)
    print(f"\nregistry: +{len(new_rows)} rows -> {len(registry)} total "
          f"({registry['run_id'].nunique()} runs) at {REGISTRY.relative_to(BENCH)}")


if __name__ == "__main__":
    main()
