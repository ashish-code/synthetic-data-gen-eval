"""CLI: python -m syndata {run,report,list}

run    configs/tabular_dataco.yaml   — execute the bake-off (skips unavailable tools)
report results/tabular_dataco       — aggregate leaderboard.md/.csv
list                                — show registered synthesizers + availability
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import pandas as pd
import psutil
import yaml

from .registry import REGISTRY, build


def _load_split(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = Path(cfg["dataset"]["processed_dir"])
    train = pd.read_parquet(d / cfg["dataset"]["train_file"])
    holdout = pd.read_parquet(d / cfg["dataset"]["holdout_file"])
    mtr = cfg["dataset"].get("max_train_rows")
    if mtr and len(train) > mtr:
        train = train.sample(n=mtr, random_state=42).reset_index(drop=True)
        # Drop categories absent from the subsample: pandas .map() on a categorical
        # iterates *categories* (not values), so unseen labels crash rdt's UniformEncoder.
        for c in train.select_dtypes(include="category").columns:
            train[c] = train[c].cat.remove_unused_categories()
    return train, holdout


def cmd_run(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    train, holdout = _load_split(cfg)
    out_root = Path(cfg["output"]["dir"])
    n = cfg["sample"].get("n_rows") or len(train)

    for name, params in cfg["synthesizers"].items():
        params = dict(params or {})
        if not params.pop("enabled", True):
            print(f"[skip] {name}: disabled in config")
            continue
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        report: dict = {"synthesizer": name, "status": "ok", "params": params}

        try:
            synth = build(name, **params)
            avail = synth.availability()
            if not avail.ok:
                report["status"] = f"unavailable: {avail.reason}"
                print(f"[skip] {name}: {avail.reason}")
                (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
                continue

            proc = psutil.Process()
            t0 = time.perf_counter()
            synth.fit(train)
            t1 = time.perf_counter()
            synthetic = synth.sample(n)
            t2 = time.perf_counter()
            report["timings"] = {
                "fit_s": round(t1 - t0, 1), "sample_s": round(t2 - t1, 1),
                "peak_mem_mb": round(proc.memory_info().rss / 2**20),
            }
            synthetic.to_parquet(out_dir / "synthetic.parquet", index=False)

            report["fidelity"], report["utility"], report["privacy"] = evaluate(
                cfg, train, holdout, synthetic, learned=synth.info().learned_from_data)
        except NotImplementedError as e:
            report["status"] = f"scaffold: {e}"
        except Exception:
            report["status"] = "error"
            report["traceback"] = traceback.format_exc()
            print(f"[error] {name}:\n{report['traceback']}")

        (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
        print(f"[done] {name}: {report['status']}")

    cmd_report(out_root)


def _align_schema(synthetic: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Coerce synthetic columns to the training schema. SDKs may hand back
    strings where train has numerics/datetimes/categoricals (e.g. mostlyai
    returns StringDtype throughout and scrambles ID-like columns); unparseable
    values become NaN — an honest representation for every metric downstream."""
    out = synthetic.copy()
    for c in train.columns:
        if c not in out.columns:
            continue
        t = train[c].dtype
        if isinstance(t, pd.CategoricalDtype):
            vals = out[c] if isinstance(out[c].dtype, pd.CategoricalDtype) else out[c].astype(str)
            out[c] = pd.Categorical(vals, categories=t.categories)
        elif pd.api.types.is_datetime64_any_dtype(t):
            out[c] = pd.to_datetime(out[c], errors="coerce")
        elif pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out[train.columns]


def evaluate(cfg: dict, train: pd.DataFrame, holdout: pd.DataFrame,
             synthetic: pd.DataFrame, learned: bool) -> tuple[dict, list, dict]:
    from .evaluation import fidelity as F
    from .evaluation import privacy as P
    from .evaluation import utility as U

    synthetic = _align_schema(synthetic, train)

    fid: dict = {}
    if learned:  # fidelity-vs-real is meaningless for rule-based generators
        if "sdmetrics_quality" in cfg["evaluation"]["fidelity"]:
            fid["sdmetrics_quality"] = F.sdmetrics_quality(train, synthetic)
        if "mostlyai_qa" in cfg["evaluation"]["fidelity"]:
            fid["mostlyai_qa"] = F.mostlyai_qa_report(train, synthetic, holdout)
    else:
        fid["note"] = "rule-based generator: fidelity-vs-real N/A by design"

    util = [U.tstr(synthetic, train, holdout, target=t["target"], kind=t["kind"])
            for t in cfg["evaluation"]["utility"]["tasks"]]

    priv: dict = {}
    pcfg = cfg["evaluation"]["privacy"]
    if learned:
        if "anonymeter" in pcfg:
            import importlib.util
            if importlib.util.find_spec("anonymeter") is not None:
                priv["anonymeter"] = P.anonymeter_attacks(
                    synthetic, train, holdout, n_attacks=pcfg["anonymeter"].get("n_attacks", 500))
            else:
                priv["anonymeter"] = {"skipped": "anonymeter not installed (numpy<1.27 pin "
                                      "conflicts with mostlyai; use .[privacy_attacks] venv)"}
        if pcfg.get("distance_metrics"):
            priv["distances"] = P.dcr_nndr(synthetic, train, holdout)
    return fid, util, priv


def cmd_report(experiment_dir: Path) -> None:
    from .evaluation.report import leaderboard, write_markdown

    df = leaderboard(experiment_dir)
    if df.empty:
        print("no reports found")
        return
    df.to_csv(experiment_dir / "leaderboard.csv", index=False)
    write_markdown(df, experiment_dir / "leaderboard.md")
    print(df.to_string(index=False))


def cmd_list() -> None:
    for name, factory in sorted(REGISTRY.items()):
        try:
            a = factory().availability() if name != "smote_baseline" else factory(target="x").availability()
            status = "available" if a.ok else a.reason
        except Exception as e:
            status = f"error: {e}"
        print(f"{name:26s} {status}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="syndata")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run"); p_run.add_argument("config", type=Path)
    p_rep = sub.add_parser("report"); p_rep.add_argument("dir", type=Path)
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args.config)
    elif args.cmd == "report":
        cmd_report(args.dir)
    else:
        cmd_list()


if __name__ == "__main__":
    main()
