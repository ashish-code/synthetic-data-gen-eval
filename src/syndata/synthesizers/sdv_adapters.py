"""SDV adapters: GaussianCopula (baseline), CTGAN, TVAE.

Notes (from study guide, verified Jul 2026, SDV 1.37.x):
- Metadata is auto-detected then patched; datetime columns must carry format.
- CTGAN/TVAE one-hot categoricals: high-cardinality columns blow up width — SDV
  will warn; keep `Order City`-like columns as category but expect slow epochs on CPU.
- License: BSL 1.1 (internal use fine). SDMetrics (evaluator) is MIT.
"""
from __future__ import annotations

import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class _SDVBase(BaseSynthesizer):
    _synth_cls_name = ""  # override

    @classmethod
    def availability(cls) -> Availability:
        return check_import("sdv")

    def _build_metadata(self, df: pd.DataFrame):
        from sdv.metadata import Metadata

        metadata = Metadata.detect_from_dataframe(data=df, table_name="dataco")
        for col in df.select_dtypes(include="datetime64[ns]").columns:
            metadata.update_column(
                column_name=col, sdtype="datetime", datetime_format="%Y-%m-%d %H:%M:%S"
            )
        return metadata

    def fit(self, train_df: pd.DataFrame) -> None:
        import sdv.single_table as st

        synth_cls = getattr(st, self._synth_cls_name)
        metadata = self._build_metadata(train_df)
        kwargs = {k: v for k, v in self.params.items() if k not in {"enabled"}}
        self._model = synth_cls(metadata, **kwargs)
        self._model.fit(train_df)

    def sample(self, n: int) -> pd.DataFrame:
        return self._model.sample(num_rows=n)


class SDVGaussianCopula(_SDVBase):
    _synth_cls_name = "GaussianCopulaSynthesizer"

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="sdv_gaussian_copula", tool="SDV", method_family="statistical/copula",
            license="BSL-1.1",
        )


class SDVCTGAN(_SDVBase):
    _synth_cls_name = "CTGANSynthesizer"

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="sdv_ctgan", tool="SDV", method_family="GAN (CTGAN)",
            license="BSL-1.1", needs_gpu=True,
        )


class SDVTVAE(_SDVBase):
    _synth_cls_name = "TVAESynthesizer"

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="sdv_tvae", tool="SDV", method_family="VAE (TVAE)",
            license="BSL-1.1", needs_gpu=True,
        )
