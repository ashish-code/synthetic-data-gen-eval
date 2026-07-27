"""Re-score a saved synthetic.parquet without re-fitting the synthesizer.

Useful when evaluation crashed after an expensive fit/sample (the parquet is
already on disk), or when re-scoring with an updated metric stack.

Usage: python scripts/rescore.py configs/tabular_dataco_quick.yaml mostlyai_argn
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from syndata.cli import _align_schema, _load_split


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    import faulthandler
    faulthandler.enable()

    from syndata.evaluation import fidelity as F
    from syndata.evaluation import privacy as P
    from syndata.evaluation import utility as U

    config_path, name = Path(sys.argv[1]), sys.argv[2]
    cfg = yaml.safe_load(config_path.read_text())
    train, holdout = _load_split(cfg)
    out_dir = Path(cfg["output"]["dir"]) / name
    synthetic = _align_schema(pd.read_parquet(out_dir / "synthetic.parquet"), train)
    report = json.loads((out_dir / "report.json").read_text())
    report["fidelity"], report["utility"], report["privacy"] = {}, [], {}

    def save() -> None:
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))

    # Stage by stage, saving after each, so a crash keeps everything earned so far.
    log("[stage] sdmetrics_quality ...")
    report["fidelity"]["sdmetrics_quality"] = F.sdmetrics_quality(train, synthetic)
    save(); log("[stage] sdmetrics_quality done")

    log("[stage] tstr ...")
    report["utility"] = [U.tstr(synthetic, train, holdout, target=t["target"], kind=t["kind"])
                         for t in cfg["evaluation"]["utility"]["tasks"]]
    save(); log("[stage] tstr done")

    log("[stage] dcr_nndr ...")
    report["privacy"]["distances"] = P.dcr_nndr(synthetic, train, holdout)
    report["privacy"]["anonymeter"] = {"skipped": "anonymeter not installed (separate venv)"}
    save(); log("[stage] dcr_nndr done")

    log("[stage] mostlyai_qa ...")
    try:
        report["fidelity"]["mostlyai_qa"] = F.mostlyai_qa_report(train, synthetic, holdout)
    except Exception as e:  # QA report is a nice-to-have; don't lose the rest
        report["fidelity"]["mostlyai_qa"] = {"failed": str(e)}
    save(); log("[stage] mostlyai_qa done")

    report["status"] = "ok"
    report.pop("traceback", None)
    save()
    log(f"[rescored] {name}: ok")


if __name__ == "__main__":
    main()
