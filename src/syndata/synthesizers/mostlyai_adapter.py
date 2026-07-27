"""MOSTLY AI SDK adapter — TabularARGN in LOCAL mode (Apache-2.0).

Vendor caveat (Jul 2026): MOSTLY AI GmbH ceased operations Mar 2026; brand now
Syntho's. The SDK remains Apache-2.0 and fork-safe — pin the version.

DP variant: TabularARGN supports opt-in DP-SGD; expect a fidelity cost. Run the
non-DP baseline first so the epsilon-vs-accuracy trade-off is measurable.
"""
from __future__ import annotations

import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class MostlyAIARGN(BaseSynthesizer):
    @classmethod
    def availability(cls) -> Availability:
        return check_import("mostlyai")

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="mostlyai_argn", tool="MOSTLY AI SDK", method_family="any-order AR (TabularARGN)",
            license="Apache-2.0",
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        from mostlyai.sdk import MostlyAI

        self._mostly = MostlyAI(local=True)
        tabular_config: dict = {
            "max_training_time": self.params.get("max_training_time_min", 30),
        }
        if self.params.get("max_sample_size"):  # cap rows used for training (RAM-constrained hosts)
            tabular_config["max_sample_size"] = int(self.params["max_sample_size"])
        # DP: accept benchmark-style (differential_privacy: true + dp_epsilon/dp_delta)
        # and legacy dp_max_epsilon. SDK fields: max_epsilon, delta (domain.py).
        dp_epsilon = self.params.get("dp_epsilon", self.params.get("dp_max_epsilon"))
        if self.params.get("differential_privacy") or dp_epsilon is not None:
            dp_cfg: dict = {}
            if dp_epsilon is not None:
                dp_cfg["max_epsilon"] = float(dp_epsilon)
            if self.params.get("dp_delta") is not None:
                dp_cfg["delta"] = float(self.params["dp_delta"])
            tabular_config["differential_privacy"] = dp_cfg
        self._generator = self._mostly.train(
            config={
                "name": "syndata-dataco",
                "tables": [{
                    "name": "dataco",
                    "data": train_df,
                    "tabular_model_configuration": tabular_config,
                }],
            }
        )

    def sample(self, n: int) -> pd.DataFrame:
        sd = self._mostly.generate(self._generator, size=n)
        return sd.data()


class MostlyAIARGNDP(MostlyAIARGN):
    """DP-SGD variant; config supplies dp_max_epsilon."""

    @classmethod
    def info(cls) -> SynthesizerInfo:
        base = super().info()
        base.name = "mostlyai_argn_dp"
        base.method_family += " + DP-SGD"
        return base
