"""Benchmark backend-id resolution (07_Benchmark Phase 1).

The benchmark's experiment configs reference tool backends by dotted id
(e.g. ``sdv.ctgan``, ``mostlyai.tabular_argn``, ``baseline.smote_nc``).
This module maps those ids onto the harness's existing adapters and
translates benchmark params into adapter params.

Division of labour:
- ``train_subsample`` is a RUNNER concern (subsample before fit) — stripped here.
- ``seed`` is passed to adapters that accept a random_state; global RNGs are
  seeded via :func:`seed_everything` for libraries without a seed parameter
  (SDV, mostlyai).
"""
from __future__ import annotations

import os
import random

import numpy as np

from .synthesizers.base import BaseSynthesizer
from .synthesizers.baseline_adapters import IndependentSampler, SMOTEBaseline
from .synthesizers.mostlyai_adapter import MostlyAIARGN
from .synthesizers.sdv_adapters import SDVCTGAN, SDVGaussianCopula, SDVTVAE
from .synthesizers.synthcity_adapter import SynthcityPlugin

# Params consumed by the runner, never forwarded to adapters.
RUNNER_PARAMS = {"train_subsample"}


def seed_everything(seed: int) -> None:
    """Best-effort global determinism for libraries without a seed kwarg."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def _adapter_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in RUNNER_PARAMS}


def build_backend(backend: str, target: str, seed: int, params: dict) -> BaseSynthesizer:
    """Resolve a benchmark backend id to a configured adapter instance."""
    p = _adapter_params(dict(params or {}))

    if backend == "sdv.gaussian_copula":
        return SDVGaussianCopula(**p)
    if backend == "sdv.ctgan":
        return SDVCTGAN(**p)  # epochs, batch_size pass straight to CTGANSynthesizer
    if backend == "sdv.tvae":
        return SDVTVAE(**p)
    if backend == "mostlyai.tabular_argn":
        # differential_privacy / dp_epsilon / dp_delta / max_sample_size are
        # handled inside the adapter; mostlyai has no exposed seed.
        return MostlyAIARGN(**p)
    if backend.startswith("synthcity."):
        plugin = backend.split(".", 1)[1]
        return SynthcityPlugin(plugin=plugin, random_state=seed, **p)
    if backend == "baseline.independent_marginals":
        return IndependentSampler(random_state=seed, **p)
    if backend == "baseline.smote_nc":
        return SMOTEBaseline(target=target, random_state=seed, **p)
    raise KeyError(f"Unknown backend id '{backend}'")
