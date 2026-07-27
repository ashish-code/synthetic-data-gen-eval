"""Fidelity: does synthetic match the real joint distribution?

Two independent report families so no vendor grades its own homework:
- SDMetrics (MIT): column shapes (KS/TV) + pair trends (corr/contingency).
- mostlyai-qa (Apache-2.0): uni/bi-variate accuracy (100-TVD), centroid similarity.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def sdmetrics_quality(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, Any]:
    from sdmetrics.reports.single_table import QualityReport
    from sdv.metadata import Metadata

    metadata = Metadata.detect_from_dataframe(data=real, table_name="t")
    meta_dict = metadata.to_dict()["tables"]["t"]
    report = QualityReport()
    report.generate(real, synthetic, meta_dict, verbose=False)
    props = report.get_properties()
    return {
        "overall_score": float(report.get_score()),
        "column_shapes": float(props.loc[props.Property == "Column Shapes", "Score"].iloc[0]),
        "column_pair_trends": float(props.loc[props.Property == "Column Pair Trends", "Score"].iloc[0]),
    }


def mostlyai_qa_report(real_train: pd.DataFrame, synthetic: pd.DataFrame,
                       real_holdout: pd.DataFrame | None = None,
                       max_embeddings: int | None = 10_000,
                       report_path: str | None = None) -> dict[str, Any]:
    """mostlyai-qa: accuracy + (with holdout) DCR-share/NNDR-style distances.

    Distances are reported for completeness but MUST NOT be presented as privacy
    guarantees (arXiv:2505.01524 'The DCR Delusion'). Attack-based evidence lives
    in privacy.py.

    max_embeddings caps the embedding-based similarity sample (the dominant cost
    on >50k-row frames). report_path controls where the HTML lands (default: a
    temp file, discarded) — qa.report always writes one.
    """
    import tempfile
    from pathlib import Path

    from mostlyai import qa

    if report_path is None:
        report_path = str(Path(tempfile.mkdtemp(prefix="mqa_")) / "model-report.html")
    _, metrics = qa.report(
        syn_tgt_data=synthetic, trn_tgt_data=real_train, hol_tgt_data=real_holdout,
        max_sample_size_embeddings=max_embeddings, report_path=report_path,
    )
    d = metrics.model_dump()
    return {
        "accuracy_overall": d.get("accuracy", {}).get("overall"),
        "accuracy_univariate": d.get("accuracy", {}).get("univariate"),
        "accuracy_bivariate": d.get("accuracy", {}).get("bivariate"),
        "similarity": d.get("similarity"),
        "distances_NOT_A_PRIVACY_GUARANTEE": d.get("distances"),
    }
