"""Name -> adapter factory. Adding a tool = one import line + one dict entry."""
from __future__ import annotations

from typing import Callable

from .synthesizers.base import BaseSynthesizer
from .synthesizers.baseline_adapters import IndependentSampler, SMOTEBaseline
from .synthesizers.dbldatagen_adapter import DbldatagenSpec
from .synthesizers.mostlyai_adapter import MostlyAIARGN, MostlyAIARGNDP
from .synthesizers.nemo_adapter import NeMoDataDesigner
from .synthesizers.sdv_adapters import SDVCTGAN, SDVGaussianCopula, SDVTVAE
from .synthesizers.synthcity_adapter import SynthcityPlugin

REGISTRY: dict[str, Callable[..., BaseSynthesizer]] = {
    "independent_baseline": IndependentSampler,
    "smote_baseline": SMOTEBaseline,
    "sdv_gaussian_copula": SDVGaussianCopula,
    "sdv_ctgan": SDVCTGAN,
    "sdv_tvae": SDVTVAE,
    "mostlyai_argn": MostlyAIARGN,
    "mostlyai_argn_dp": MostlyAIARGNDP,
    "synthcity_ddpm": lambda **p: SynthcityPlugin(plugin="ddpm", **p),
    "synthcity_arf": lambda **p: SynthcityPlugin(plugin="arf", **p),
    "nemo_data_designer": NeMoDataDesigner,
    "dbldatagen_spec": DbldatagenSpec,
}


def build(name: str, **params) -> BaseSynthesizer:
    if name not in REGISTRY:
        raise KeyError(f"Unknown synthesizer '{name}'. Known: {sorted(REGISTRY)}")
    return REGISTRY[name](**params)
