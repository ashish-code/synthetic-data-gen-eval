#!/usr/bin/env python3
"""
run_bakeoff.py — Phase 1 step 4: fit each backend on a split's train, sample
synthetic rows, and write runs/<run_id>/{synthetic/,metrics/,logs/,manifest.json}.

One run_id per (experiment config x seed):  <dataset>__<tool>__s<seed>
Resumable: a run whose manifest says status=ok is skipped (use --force to redo).

The synthesizer adapters live in the `syndata` harness repo (installed editable
in the venv). Backend ids in configs (sdv.ctgan, mostlyai.tabular_argn,
baseline.*, synthcity.tvae) resolve via syndata.backends.build_backend.

synthcity cannot co-install with mostlyai (numpy pin conflict), so synthcity
backends are dispatched to a dedicated venv via subprocess. Set SYNTHCITY_PYTHON
to that venv's python.exe (default: <syndata repo>/.venv-synthcity/Scripts/python.exe).

Usage:
    python scripts/run_bakeoff.py configs/adult__sdv_ctgan.yaml     # all 3 seeds
    python scripts/run_bakeoff.py configs/*.yaml                    # everything
    python scripts/run_bakeoff.py configs/x.yaml --seed 42          # one seed
    python scripts/run_bakeoff.py configs/x.yaml --force            # redo
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

BENCH = Path(__file__).resolve().parents[1]
RUNS = BENCH / "runs"

# Keep CPU runs polite on a 16 GB laptop.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")

# synthcity conflicts with mostlyai (numpy pin) so it lives in a dedicated venv.
# Point SYNTHCITY_PYTHON at that venv's interpreter; default assumes a sibling
# `.venv-synthcity` next to this repo. See README "synthcity note".
DEFAULT_SYNTHCITY_PYTHON = os.environ.get(
    "SYNTHCITY_PYTHON",
    str(Path(__file__).resolve().parents[2] / ".venv-synthcity" / "Scripts" / "python.exe"),
)


def log(fh, msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def load_split(cfg: dict) -> tuple[pd.DataFrame, dict]:
    split_dir = BENCH / cfg["split"]
    train = pd.read_parquet(split_dir / "train.parquet")
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    return train, manifest


def stratified_subsample(df: pd.DataFrame, target: str, n: int, seed: int) -> pd.DataFrame:
    """Deterministic stratified subsample — preserves class balance (fraud!)."""
    if len(df) <= n:
        return df
    frac = n / len(df)
    parts = [grp.sample(n=max(1, int(round(len(grp) * frac))), random_state=seed)
             for _, grp in df.groupby(target, sort=True)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def balanced_variant(synthetic: pd.DataFrame, target: str, n_per_class: int,
                     seed: int) -> pd.DataFrame | None:
    """Class-balanced resample of the natural synthetic output (rebalancing
    vignette). Upsamples minority with replacement if needed; None if the
    synthetic data collapsed to a single class."""
    classes = synthetic[target].dropna().unique()
    if len(classes) < 2:
        return None
    parts = []
    for c in classes:
        grp = synthetic[synthetic[target] == c]
        parts.append(grp.sample(n=n_per_class, replace=len(grp) < n_per_class,
                                random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def lib_versions() -> dict:
    out = {}
    for lib in ("sdv", "mostlyai", "synthcity", "imbalanced-learn", "sdmetrics", "numpy", "torch"):
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def dispatch_to_synthcity_venv(config_path: Path, seed: int, force: bool) -> int:
    py = os.environ.get("SYNTHCITY_PYTHON", DEFAULT_SYNTHCITY_PYTHON)
    if not Path(py).exists():
        raise FileNotFoundError(
            f"synthcity venv python not found at {py} — set SYNTHCITY_PYTHON")
    cmd = [py, str(Path(__file__).resolve()), str(config_path), "--seed", str(seed)]
    if force:
        cmd.append("--force")
    print(f"  [dispatch] synthcity venv: {' '.join(cmd[1:])}", flush=True)
    return subprocess.run(cmd, cwd=BENCH).returncode


def run_one(config_path: Path, cfg: dict, seed: int, force: bool) -> str:
    run_id = f"{cfg['id']}__s{seed}"
    out = RUNS / run_id
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("status") == "ok":
            print(f"[skip] {run_id}: already ok", flush=True)
            return "skip"

    backend = cfg["backend"]
    # synthcity lives in its own venv — hand the whole run over.
    if backend.startswith("synthcity.") and importlib.util.find_spec("synthcity") is None:
        rc = dispatch_to_synthcity_venv(config_path, seed, force)
        return "ok" if rc == 0 else "error"

    from syndata.backends import build_backend, seed_everything
    from syndata.cli import _align_schema

    for sub in ("synthetic", "metrics", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "run_id": run_id, "experiment": cfg["id"], "dataset": cfg["dataset"],
        "tool": cfg["tool"], "backend": backend, "family": cfg.get("family"),
        "seed": seed, "params": cfg.get("params") or {},
        "utility_target": cfg["utility_target"],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lib_versions": lib_versions(), "status": "running",
    }

    with open(out / "logs" / "run.log", "a", encoding="utf-8") as fh:
        try:
            import psutil

            target = cfg["utility_target"]
            params = dict(cfg.get("params") or {})
            train, split_manifest = load_split(cfg)
            manifest["split_train_hash"] = split_manifest.get("train_hash")
            n_sample = len(train)

            fit_df = train
            cap = params.get("train_subsample")
            if cap and len(train) > int(cap):
                fit_df = stratified_subsample(train, target, int(cap), seed)
                log(fh, f"{run_id}: train subsampled {len(train):,} -> {len(fit_df):,}")
            manifest["n_train_full"] = len(train)
            manifest["n_train_fit"] = len(fit_df)

            seed_everything(seed)
            synth = build_backend(backend, target, seed, params)
            avail = synth.availability()
            if not avail.ok:
                manifest["status"] = f"unavailable: {avail.reason}"
                log(fh, f"{run_id}: {manifest['status']}")
                manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
                return "unavailable"

            proc = psutil.Process()
            log(fh, f"{run_id}: fit on {len(fit_df):,} rows ...")
            t0 = time.perf_counter()
            synth.fit(fit_df)
            t1 = time.perf_counter()
            log(fh, f"{run_id}: sample {n_sample:,} rows ...")
            synthetic = synth.sample(n_sample)
            t2 = time.perf_counter()

            synthetic = _align_schema(synthetic, train)
            synthetic.to_parquet(out / "synthetic" / "synthetic.parquet", index=False)
            manifest["timings"] = {
                "fit_s": round(t1 - t0, 1), "sample_s": round(t2 - t1, 1),
                "peak_mem_mb": round(proc.memory_info().rss / 2**20),
            }
            manifest["n_synthetic"] = len(synthetic)

            # Rebalancing vignette: class-balanced variant for the fraud dataset.
            if cfg["dataset"] == "creditcard_fraud":
                bal = balanced_variant(synthetic, target, n_per_class=10_000, seed=seed)
                if bal is not None:
                    bal.to_parquet(out / "synthetic" / "synthetic_balanced.parquet", index=False)
                    manifest["balanced_variant"] = {
                        "n_per_class": 10_000,
                        "method": "class-stratified resample (with replacement if minority "
                                  "short) of the natural synthetic output",
                    }
                else:
                    manifest["balanced_variant"] = {
                        "skipped": "synthetic output contains a single class"}

            manifest["status"] = "ok"
            log(fh, f"{run_id}: ok (fit {manifest['timings']['fit_s']}s, "
                    f"sample {manifest['timings']['sample_s']}s)")
        except Exception:
            manifest["status"] = "error"
            manifest["traceback"] = traceback.format_exc()
            log(fh, f"{run_id}: ERROR\n{manifest['traceback']}")
        finally:
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest["status"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="+", type=Path, help="experiment config YAML(s)")
    ap.add_argument("--seed", type=int, default=None, help="run one seed only")
    ap.add_argument("--force", action="store_true", help="rerun even if status=ok")
    args = ap.parse_args()

    statuses: dict[str, str] = {}
    for cp in args.configs:
        cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
        seeds = [args.seed] if args.seed is not None else cfg["seeds"]
        for seed in seeds:
            statuses[f"{cfg['id']}__s{seed}"] = run_one(cp.resolve(), cfg, seed, args.force)

    print("\n=== bake-off summary ===")
    for rid, st in statuses.items():
        print(f"  {st:12s} {rid}")
    bad = [r for r, s in statuses.items() if s not in ("ok", "skip")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
