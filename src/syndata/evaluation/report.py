"""Aggregate per-synthesizer report.json files into a leaderboard."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def leaderboard(experiment_dir: Path) -> pd.DataFrame:
    rows = []
    for rp in sorted(experiment_dir.glob("*/report.json")):
        r = json.loads(rp.read_text())
        flat = {
            "synthesizer": r["synthesizer"],
            "status": r["status"],
            "fit_s": r.get("timings", {}).get("fit_s"),
            "sample_s": r.get("timings", {}).get("sample_s"),
            "peak_mem_mb": r.get("timings", {}).get("peak_mem_mb"),
            "sdm_quality": r.get("fidelity", {}).get("sdmetrics_quality", {}).get("overall_score"),
            "mqa_accuracy": r.get("fidelity", {}).get("mostlyai_qa", {}).get("accuracy_overall"),
            "inference_risk": r.get("privacy", {}).get("anonymeter", {}).get("inference_risk"),
        }
        for t in r.get("utility", []):
            key = f"util_{t['target']}"
            flat[key] = t.get("utility_retention")
        rows.append(flat)
    df = pd.DataFrame(rows)
    return df.sort_values("sdm_quality", ascending=False, na_position="last") if len(df) else df


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    lines = ["# Bake-off leaderboard", "", df.to_markdown(index=False), "",
             "- `util_*` = TSTR/TRTR retention (1.0 = synthetic as good as real)",
             "- `inference_risk` = Anonymeter attacker advantage (lower is better; <0.1 ok)",
             "- Distance metrics intentionally excluded from the headline table."]
    path.write_text("\n".join(lines), encoding="utf-8")
