"""NVIDIA NeMo Data Designer adapter — credential-gated.

Data Designer (OSS lib `data-designer`, Apache-2.0) builds a column DAG of
statistical samplers + LLM-generated columns. For the TABULAR track it is a
from-scratch/spec-driven generator (like dbldatagen but richer); the true
learned-tabular Gretel heir is NeMo Safe Synthesizer (microservice, needs GPUs)
— out of scope for the local bake-off, stubbed here for the record.

Credentials: set NVIDIA_API_KEY (build.nvidia.com free tier) or point
SYNDATA_LLM_ENDPOINT at any OpenAI-compatible endpoint.

Fidelity caveat: from-scratch generation is NOT learned from DataCo, so
fidelity metrics vs real data are N/A by design (learned_from_data=False);
its value in this repo is the text/Q&A tracks and schema-driven augmentation.
"""
from __future__ import annotations

import os

import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class NeMoDataDesigner(BaseSynthesizer):
    @classmethod
    def availability(cls) -> Availability:
        imp = check_import("data_designer")
        if not imp.ok:
            return imp
        if not (os.environ.get("NVIDIA_API_KEY") or os.environ.get("SYNDATA_LLM_ENDPOINT")):
            return Availability(False, "set NVIDIA_API_KEY or SYNDATA_LLM_ENDPOINT")
        return Availability(True)

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="nemo_data_designer", tool="NeMo Data Designer", method_family="sampler/LLM column DAG",
            license="Apache-2.0", needs_credentials=True, learned_from_data=False,
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        # From-scratch generator: "fit" = derive a column spec from the schema.
        # A fuller implementation would map dtype+cardinality -> sampler configs
        # (CATEGORY for low-card, GAUSSIAN/SCIPY fits for numeric, DATETIME ranges).
        self._schema = {
            c: {
                "dtype": str(t),
                "categories": (train_df[c].dropna().unique().tolist()[:1000]
                               if str(t) in ("category", "object") else None),
                "min": (train_df[c].min() if pd.api.types.is_numeric_dtype(t) else None),
                "max": (train_df[c].max() if pd.api.types.is_numeric_dtype(t) else None),
            }
            for c, t in train_df.dtypes.items()
        }
        raise NotImplementedError(
            "Tabular from-scratch spec-building is scaffolded; see src/syndata/tracks/ "
            "for the text/Q&A pipelines where Data Designer is the primary engine."
        )

    def sample(self, n: int) -> pd.DataFrame:
        raise NotImplementedError
