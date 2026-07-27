# scripts/ — Phase 1 run order

These scripts turn the three raw datasets into a scored, reportable bake-off.
Run them **on your machine** in your `syndata` venv (Python 3.12) — the cloud
sandbox can't reach Kaggle/UCI and has no GPU, but none of Phase 1 needs one.

> Everything here is **$0** and CPU-only. Prereqs: `pip install pyyaml pandas pyarrow kaggle`
> plus the synthesizer libs (`sdv`, `mostlyai`, `synthcity`, `imbalanced-learn`) and
> evaluators (`sdmetrics`, `mostlyai-qa`) into the same venv.

## The five steps

```
1. download_data.py   raw datasets  -> data/raw/         (+ sha256 into catalog.yaml)
2. make_splits.py     raw           -> data/splits/      (train/holdout + manifest.json)
3. gen_configs.py     phase1_matrix -> configs/*.yaml    (21 experiment configs)
4. <syndata harness>  configs       -> runs/<run_id>/    (synthetic data + per-run metrics)
5. build_report.py    registry      -> reports/          (interactive HTML + PDF)
```

### 1. Download

```bash
python scripts/download_data.py            # Adult via HTTP; fraud + DataCo via Kaggle CLI
python scripts/download_data.py --check    # re-verify sha256 without re-downloading
```

Kaggle needs a free token at `~/.kaggle/kaggle.json` (Windows:
`%USERPROFILE%\.kaggle\kaggle.json`) — Kaggle → Account → *Create New API Token*.
Accept each dataset's terms on its page once, or the CLI 403s. Raw files are
immutable; the script records a sha256 per file so any later edit is caught.

### 2. Split

```bash
python scripts/make_splits.py              # deterministic stratified 80/20, seed=42
```

Writes `data/splits/<dataset>/{train,holdout}.parquet` + `manifest.json`
(row counts, class balance, hashes). Train feeds the synthesizers; the holdout
is never seen during synthesis and is used for TSTR utility and the privacy DCR
baseline. Stratification keeps the fraud minority class (~0.17%) proportional in
both splits.

### 3. Generate configs

```bash
python scripts/gen_configs.py              # expand the matrix
python scripts/gen_configs.py --list       # preview names only
```

Edit `configs/phase1_matrix.yaml` (the grid), then regenerate — never hand-edit
the `<dataset>__<tool>.yaml` outputs (they're overwritten). Current grid:
**3 datasets × 7 tools × 3 seeds**. Tools: `sdv_gaussiancopula`, `sdv_ctgan`,
`mostlyai_argn`, `mostlyai_argn_dp` (the privacy-dial demo), `synthcity_tvae`,
`baseline_independent`, `baseline_smotenc`. (`ydata_default` is defined but
`enabled: false` — flip it on for a breadth check.)

### 4. Run the bake-off (syndata harness)

The harness lives in the `syndata` repo (outside this workspace). Point it at
`configs/` and this benchmark root; for each config it fits the backend on
`train`, samples synthetic rows, and writes `runs/<run_id>/{synthetic/,metrics/,
logs/,manifest.json}`. Backend ids in the configs (`sdv.ctgan`,
`mostlyai.tabular_argn`, `synthcity.tvae`, `baseline.*`) map to the harness's
adapters.

Laptop compute caps are already baked into the configs: deep models
(`deep: true`) get `train_subsample: 50000` on the big datasets, CTGAN epochs are
capped at 100, MOSTLY AI `max_sample_size: 40000`. For long CPU runs use a
background process with a **unique** log filename, e.g. PowerShell:

```powershell
$env:PYTHONUTF8=1; $env:LOKY_MAX_CPU_COUNT=2
Start-Process -NoNewWindow python -ArgumentList `
  "run_bakeoff.py --config configs/creditcard_fraud__sdv_ctgan.yaml" `
  -RedirectStandardOutput "runs/logs/ccf_ctgan_$(Get-Date -f yyyyMMdd_HHmmss).log"
```

### 5. Score + report

Scoring appends one long-format row per (dataset × tool × seed × metric) to
`results/registry.parquet` — the single source of truth. `build_report.py` reads
only that registry and regenerates `reports/html/` (interactive dashboard) and
`reports/pdf/`, so re-running any experiment refreshes the report automatically.
The two hero charts: the privacy–utility Pareto scatter and the TSTR-gap bars.
`build_narrative_report.py` additionally renders the comprehensive PDF report.

## Reproducibility contract

- Raw data immutable + sha256-checked (`catalog.yaml`).
- One deterministic split, seed=42, recorded in each `manifest.json`.
- Fixed model seeds `[42, 43, 44]` → variance bands.
- Append-only `registry.parquet`; report is a pure function of it.
