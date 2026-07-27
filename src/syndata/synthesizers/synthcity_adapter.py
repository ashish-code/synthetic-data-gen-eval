"""synthcity plugin adapter — one class, any plugin (ddpm, arf, nflow, ctgan, ...).

synthcity (Apache-2.0, van der Schaar lab) gives us a zoo of research models —
notably TabDDPM-style diffusion ('ddpm') and adversarial random forests ('arf')
— without writing one adapter per model.

WARNING: synthcity pins dependencies aggressively; install `.[synthcity]` in a
SEPARATE venv if the core env resolver complains. Adapters exchange parquet on
disk, so cross-venv runs are fine (run per-tool, then `syndata report`).
"""
from __future__ import annotations

import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class SynthcityPlugin(BaseSynthesizer):
    """Params: plugin (str, e.g. 'ddpm'), plus plugin kwargs (n_iter, ...)."""

    @classmethod
    def availability(cls) -> Availability:
        return check_import("synthcity")

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="synthcity_plugin", tool="synthcity", method_family="plugin zoo (ddpm/arf/nflow/...)",
            license="Apache-2.0", needs_gpu=True,
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        from synthcity.plugins import Plugins
        from synthcity.plugins.core.dataloader import GenericDataLoader

        plugin_name = self.params.get("plugin", "ddpm")
        kwargs = {k: v for k, v in self.params.items() if k not in {"plugin", "enabled"}}
        self._model = Plugins().get(plugin_name, **kwargs)
        # synthcity dislikes pandas categorical/datetime dtypes — flatten
        df = train_df.copy()
        for c in df.select_dtypes(include="datetime64[ns]").columns:
            df[c] = df[c].astype("int64")
        for c in df.select_dtypes(include="category").columns:
            df[c] = df[c].astype(str)
        self._schema = train_df.dtypes
        self._model.fit(GenericDataLoader(df))

    def sample(self, n: int) -> pd.DataFrame:
        out = self._model.generate(count=n).dataframe()
        # restore dtypes best-effort
        for c, t in self._schema.items():
            if str(t) == "datetime64[ns]" and c in out.columns:
                out[c] = pd.to_datetime(out[c].astype("int64"), errors="coerce")
        return out
