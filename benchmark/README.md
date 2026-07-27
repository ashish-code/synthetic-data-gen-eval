# Benchmark — comparative SDG evaluation

The reproducible bake-off that drives the results in this repository: **3 datasets ×
7 tools × 3 seeds = 63 runs**, each scored across four metric families (fidelity,
utility, privacy, compliance) into a single append-only registry, from which the
[reports](reports/) are regenerated as a pure function.

This folder wraps the [`syndata`](../src/syndata/) harness — the harness supplies the
synthesizer adapters and the metric implementations; the scripts here orchestrate
data acquisition, the run grid, scoring, and reporting.

## Folder map

```
benchmark/
├── data/        catalog.yaml (dataset registry + sha256) · DATASETS.md   [raw/splits gitignored]
├── configs/     experiment_matrix.yaml (the grid) + 21 generated per-experiment YAMLs
├── scripts/     download · split · gen-configs · run · score · build-report
├── results/     registry.parquet — the single source of truth (2,443 scored rows)
└── reports/     html/ (interactive dashboard) · pdf/ (comprehensive report) · assets/
```

`runs/` (per-run synthetic data + manifests) is regenerated locally and gitignored;
the scored metrics it produced live in `results/registry.parquet`, which **is**
committed so the reports reproduce without re-running the grid.

## The five steps

```
1. download_data.py   catalog → data/raw/        (+ sha256, provenance-checked)
2. make_splits.py     raw     → data/splits/      (deterministic stratified 80/20, seed 42)
3. gen_configs.py     matrix  → configs/*.yaml    (21 experiment configs)
4. run_bakeoff.py     configs → runs/<run_id>/    (fit → sample → synthetic + manifest)
5. score_runs.py      runs    → results/registry.parquet   (4 metric families, append-only)
   build_report.py / build_narrative_report.py → reports/  (dashboard + comprehensive PDF)
```

Data acquisition needs a free [Kaggle API token](https://www.kaggle.com/docs/api)
at `~/.kaggle/kaggle.json` (Adult is direct HTTP; Credit-Card Fraud and DataCo are
Kaggle) and one-time acceptance of each dataset's terms on its Kaggle page. Raw files
are immutable and sha256-checked; any later edit is caught automatically.

## Compute notes

The whole grid runs on a 16 GB CPU laptop at $0. Deep models subsample to ≤50k training
rows on the large datasets; CTGAN epochs are capped; MOSTLY AI uses a bounded sample
size. For long runs use a background process with a unique log filename and set
`PYTHONUTF8=1`, `LOKY_MAX_CPU_COUNT=2`.

**synthcity note.** synthcity pins dependencies that conflict with mostlyai (numpy /
torch), so it lives in a dedicated virtual environment. `run_bakeoff.py` dispatches
synthcity runs to it via subprocess — point `SYNTHCITY_PYTHON` at that interpreter
(default: a sibling `.venv-synthcity`). The two environments exchange parquet on disk,
so cross-venv runs compose cleanly.

## Reproducibility contract

- Raw data immutable + sha256-checked (`data/catalog.yaml`).
- One deterministic split, seed 42, recorded in each split's `manifest.json`.
- Fixed model seeds `[42, 43, 44]` → variance bands on every metric.
- Append-only `results/registry.parquet`; the reports are a pure function of it, so
  re-running any experiment refreshes the reports with no manual edits.

See [`../docs/evaluation_protocol.md`](../docs/evaluation_protocol.md) for the full
metric definitions and rationale, and the top-level [README](../README.md) for results.
