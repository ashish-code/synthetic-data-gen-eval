"""dbldatagen adapter — rule-based Spark generation (Databricks Labs).

Runs on plain pyspark locally (no Databricks needed) but its role differs from
learned synthesizers: distributions/correlations are hand-specified, so
fidelity-vs-real metrics are N/A by design (learned_from_data=False). Its value:
volume/scale testing, referentially-intact test data, and as the Databricks-
native path when the bake-off moves onto a workspace.

`scriptDataGeneratorFromData` can reverse-engineer a starting spec from a real
Spark DataFrame — a pragmatic middle ground worth exploring on-cluster.
"""
from __future__ import annotations

import pandas as pd

from .base import Availability, BaseSynthesizer, SynthesizerInfo, check_import


class DbldatagenSpec(BaseSynthesizer):
    @classmethod
    def availability(cls) -> Availability:
        for mod in ("dbldatagen", "pyspark"):
            a = check_import(mod)
            if not a.ok:
                return a
        return Availability(True)

    @classmethod
    def info(cls) -> SynthesizerInfo:
        return SynthesizerInfo(
            name="dbldatagen_spec", tool="dbldatagen", method_family="rule-based Spark spec",
            license="Databricks License (source-available)", learned_from_data=False,
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        # Rule-based: derive naive per-column specs from the schema (uniform ranges,
        # weighted categories). Deliberately simple — the point of this adapter is
        # to quantify how far hand-specified data lags learned synthesis.
        self._train = train_df

    def sample(self, n: int) -> pd.DataFrame:
        import dbldatagen as dg
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.master("local[*]").appName("syndata").getOrCreate()
        spec = dg.DataGenerator(spark, rows=n, partitions=4)
        for c, t in self._train.dtypes.items():
            col = c.replace(" ", "_")
            if pd.api.types.is_numeric_dtype(t):
                spec = spec.withColumn(col, "double" if "float" in str(t) else "int",
                                       minValue=float(self._train[c].min()),
                                       maxValue=float(self._train[c].max()), random=True)
            elif str(t) in ("category", "object"):
                vc = self._train[c].value_counts().head(100)
                spec = spec.withColumn(col, "string", values=[str(v) for v in vc.index],
                                       weights=[int(w) for w in vc.to_numpy()], random=True)
            else:  # datetime
                spec = spec.withColumn(col, "timestamp",
                                       begin=str(self._train[c].min()), end=str(self._train[c].max()),
                                       interval="1 minute", random=True)
        out = spec.build().toPandas()
        out.columns = list(self._train.columns)
        return out
