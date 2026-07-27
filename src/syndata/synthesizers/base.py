"""Adapter interface every synthesizer implements.

Contract:
- fit(train_df) may be a no-op (rule-based tools like dbldatagen).
- sample(n) returns a DataFrame with the SAME schema as train_df.
- availability() lets the runner skip tools that aren't installed/credentialed
  instead of crashing the whole bake-off.
- fit/sample timings and memory are captured by the runner, not the adapter.
"""
from __future__ import annotations

import abc
import dataclasses
from typing import Any

import pandas as pd


@dataclasses.dataclass
class Availability:
    ok: bool
    reason: str = ""


@dataclasses.dataclass
class SynthesizerInfo:
    name: str
    tool: str
    method_family: str
    license: str
    needs_gpu: bool = False
    needs_credentials: bool = False
    learned_from_data: bool = True  # False => rule-based; fidelity metrics are N/A by design


class BaseSynthesizer(abc.ABC):
    """One instance per experiment run; params come from the YAML config."""

    def __init__(self, **params: Any) -> None:
        self.params = params

    @classmethod
    @abc.abstractmethod
    def availability(cls) -> Availability:
        """Cheap check: are imports/credentials present? Never import at module level."""

    @classmethod
    @abc.abstractmethod
    def info(cls) -> SynthesizerInfo:
        ...

    @abc.abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        ...

    @abc.abstractmethod
    def sample(self, n: int) -> pd.DataFrame:
        ...


def check_import(module: str) -> Availability:
    import importlib.util

    if importlib.util.find_spec(module) is None:
        return Availability(False, f"`{module}` not installed — see pyproject extras")
    return Availability(True)
