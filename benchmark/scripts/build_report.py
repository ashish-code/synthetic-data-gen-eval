#!/usr/bin/env python3
"""
build_report.py — Phase 1 step 5b: regenerate reports/ from results/registry.parquet.

The report is a PURE FUNCTION of the registry: re-running any experiment and
re-scoring refreshes the report with zero manual edits. Reads NOTHING else.

Outputs:
  reports/html/index.html   self-contained interactive dashboard (inline Chart.js)
  reports/pdf/phase1_report.pdf   via headless Edge (skipped with a warning if absent)

Usage:
    python scripts/build_report.py            # html + pdf
    python scripts/build_report.py --no-pdf
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
REGISTRY = BENCH / "results" / "registry.parquet"
ASSETS = BENCH / "reports" / "assets"
HTML_OUT = BENCH / "reports" / "html" / "index.html"
PDF_OUT = BENCH / "reports" / "pdf" / "phase1_report.pdf"

TOOL_ORDER = ["sdv_gaussiancopula", "sdv_ctgan", "mostlyai_argn", "mostlyai_argn_dp",
              "synthcity_tvae", "baseline_independent", "baseline_smotenc"]
TOOL_LABELS = {
    "sdv_gaussiancopula": "SDV GaussianCopula", "sdv_ctgan": "SDV CTGAN",
    "mostlyai_argn": "MOSTLY AI ARGN", "mostlyai_argn_dp": "MOSTLY AI ARGN + DP",
    "synthcity_tvae": "synthcity TVAE", "baseline_independent": "Baseline: independent",
    "baseline_smotenc": "Baseline: SMOTE-NC",
}
DATASET_LABELS = {"adult": "Adult / Census", "creditcard_fraud": "Credit Card Fraud",
                  "dataco_supplychain": "DataCo Supply Chain"}


# --------------------------------------------------------------------------- #
# aggregation (all pandas; the JS just renders)
# --------------------------------------------------------------------------- #
def load_registry() -> pd.DataFrame:
    if not REGISTRY.exists():
        return pd.DataFrame(columns=["dataset", "tool", "seed", "variant", "metric_family",
                                     "metric_name", "value", "run_id", "scored_utc"])
    df = pd.read_parquet(REGISTRY)
    # append-only registry: keep the latest scoring of each (run, variant, metric)
    df = (df.sort_values("scored_utc")
            .drop_duplicates(["run_id", "variant", "metric_name"], keep="last"))
    return df


def pivot_mean_std(df: pd.DataFrame, metric: str, variant: str = "natural"):
    """-> {tool: {dataset: {mean, std, n}}} for one metric."""
    d = df[(df.metric_name == metric) & (df.variant == variant)]
    out: dict = {}
    for (tool, ds), grp in d.groupby(["tool", "dataset"]):
        out.setdefault(tool, {})[ds] = {
            "mean": round(float(grp.value.mean()), 4),
            "std": round(float(grp.value.std(ddof=0)), 4),
            "n": int(len(grp)),
        }
    return out


def tool_rollup(df: pd.DataFrame, metric: str, variant: str = "natural") -> dict:
    """-> {tool: mean across datasets of per-dataset seed-means}."""
    per = pivot_mean_std(df, metric, variant)
    return {t: round(float(np.mean([v["mean"] for v in per[t].values()])), 4)
            for t in per}


def build_payload(df: pd.DataFrame) -> dict:
    tools = [t for t in TOOL_ORDER if t in df.tool.unique()]
    datasets = [d for d in DATASET_LABELS if d in df.dataset.unique()]
    metrics = sorted(df.metric_name.unique())

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tools": tools, "tool_labels": TOOL_LABELS, "datasets": datasets,
        "dataset_labels": DATASET_LABELS,
        "counts": {
            "runs": int(df.run_id.nunique()),
            "seeds": int(df.seed.nunique()),
            "metrics": int(df.metric_name.nunique()),
            "rows": int(len(df)),
        },
        "by_metric": {m: pivot_mean_std(df, m) for m in metrics},
        "rollup": {m: tool_rollup(df, m) for m in
                   ["utility_retention", "tstr_gap", "mia_auc", "sdm_overall",
                    "mqa_accuracy_overall", "discriminator_auc", "exact_match_fraction",
                    "dcr_p5_synthetic", "dcr_p5_holdout_baseline", "fit_s", "sample_s"]
                   if m in metrics},
        "vignette": {m: pivot_mean_std(df, m) for m in
                     ["minority_recall_real_only", "minority_recall_augmented",
                      "minority_recall_lift", "minority_precision_real_only",
                      "minority_precision_augmented", "synthetic_minority_count"]
                     if m in metrics},
        "balanced_utility": pivot_mean_std(df, "tstr_auc", "balanced") if
                            "balanced" in df.variant.unique() else {},
        "compliance": {m: pivot_mean_std(df, m) for m in metrics if m.startswith("rule_")
                       or m == "all_rules"},
        "dp_epsilon": tool_rollup(df, "dp_epsilon") if "dp_epsilon" in metrics else {},
        "wallclock_total_h": round(float(
            df[df.metric_name.isin(["fit_s", "sample_s"])].value.sum() / 3600), 2),
    }
    return payload


# --------------------------------------------------------------------------- #
# HTML template
# --------------------------------------------------------------------------- #
def render_html(payload: dict, chartjs: str) -> str:
    data_json = json.dumps(payload)
    return HTML_TEMPLATE.replace("/*__CHARTJS__*/", chartjs) \
                        .replace("__DATA_JSON__", data_json) \
                        .replace("__GENERATED__", payload["generated_utc"])


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthetic Data Bake-Off — Phase 1 Report</title>
<style>
  :root {
    color-scheme: light;
    --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
    --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10); --good:#006300;
    --s1:#2a78d6; --s2:#008300; --s3:#e87ba4; --s4:#eda100; --s5:#1baf7a;
    --s6:#eb6834; --s7:#4a3aa7; --s8:#e34948;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --muted:#898781;
      --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10); --good:#0ca30c;
      --s1:#3987e5; --s2:#008300; --s3:#d55181; --s4:#c98500; --s5:#199e70;
      --s6:#d95926; --s7:#9085e9; --s8:#e66767;
    }
  }
  * { box-sizing:border-box; margin:0; }
  body { background:var(--page); color:var(--ink);
         font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
  .wrap { max-width:1080px; margin:0 auto; padding:32px 24px 96px; }
  header.hero { padding:48px 0 24px; border-bottom:1px solid var(--border); margin-bottom:32px; }
  h1 { font-size:30px; line-height:1.2; letter-spacing:-.01em; }
  h2 { font-size:21px; margin:56px 0 6px; letter-spacing:-.01em; }
  h2 .idx { color:var(--muted); font-weight:600; margin-right:8px; }
  h3 { font-size:16px; margin:24px 0 6px; }
  p.lede { color:var(--ink2); max-width:70ch; margin:8px 0; }
  .meta { color:var(--muted); font-size:13px; margin-top:10px; }
  .tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:20px 0; }
  .tile { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .tile .v { font-size:26px; font-weight:650; }
  .tile .k { color:var(--ink2); font-size:12.5px; margin-top:2px; }
  .card { background:var(--surface); border:1px solid var(--border); border-radius:12px;
          padding:20px; margin:16px 0; }
  .chartbox { position:relative; height:380px; }
  .chartbox.tall { height:430px; }
  .note { color:var(--muted); font-size:12.5px; margin-top:10px; max-width:80ch; }
  .scroll { overflow-x:auto; }
  table { border-collapse:collapse; width:100%; font-size:13.5px; }
  th,td { text-align:right; padding:7px 10px; border-bottom:1px solid var(--grid);
          white-space:nowrap; font-variant-numeric:tabular-nums; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--ink2); font-weight:600; border-bottom:1px solid var(--axis); }
  td.best { font-weight:700; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px;
         vertical-align:0; }
  .pill { display:inline-block; font-size:12px; padding:2px 9px; border:1px solid var(--border);
          border-radius:99px; color:var(--ink2); margin:2px 4px 2px 0; }
  .empty { color:var(--muted); font-style:italic; padding:24px 0; }
  ol.reco { margin:12px 0 0 20px; } ol.reco li { margin:6px 0; color:var(--ink2); }
  ol.reco b { color:var(--ink); }
  @media print {
    body { background:#fff; } .wrap { max-width:100%; padding:0 8mm; }
    .card, section { break-inside:avoid; } h2 { margin-top:28px; }
  }
</style>
</head>
<body>
<script>/*__CHARTJS__*/</script>
<div class="wrap">

<header class="hero">
  <h1>Synthetic Data Generation — Phase 1 Bake-Off</h1>
  <p class="lede">A free, CPU-only, reproducible benchmark of open synthetic-data tools on
  three public enterprise-shaped datasets — measuring whether synthetic data is
  <b>useful</b>, <b>safe</b>, and <b>rule-compliant</b> enough to earn a funded Phase 2.</p>
  <div class="meta">Generated __GENERATED__ · pure function of <code>results/registry.parquet</code> · seeds vary per run, variance shown where ≥2 seeds</div>
</header>

<section id="s1">
  <h2><span class="idx">1</span>The opportunity</h2>
  <p class="lede">Enterprise data is locked up by privacy, contractual, and regulatory walls.
  Synthetic data promises statistically faithful stand-ins that can move freely — for analytics,
  ML augmentation, and safe sharing. This benchmark tests that promise empirically, on our
  hardware, at zero licence cost.</p>
  <div class="tiles" id="tiles"></div>
</section>

<section id="s2">
  <h2><span class="idx">2</span>What we tested</h2>
  <p class="lede">Every tool fits the same train split, samples the same row count, and is scored
  by the same dual evaluator stack (SDMetrics + mostlyai-qa) across four metric families —
  fidelity, utility (TSTR), privacy, and business-rule compliance — with baselines that keep
  deep models honest.</p>
  <div id="tested"></div>
</section>

<section id="s3">
  <h2><span class="idx">3</span>Headline results</h2>
  <div class="card">
    <h3>Privacy–utility Pareto — the money chart</h3>
    <div class="chartbox tall"><canvas id="pareto"></canvas></div>
    <div class="note">x = utility retained (TSTR AUC ÷ TRTR AUC, mean across datasets & seeds; 1.0 = synthetic trains as well as real).
    y = membership-inference attack AUC (0.5 = attacker guesses at chance; higher = privacy leak).
    The ideal corner is bottom-right. Points are labeled directly; color is a redundant cue.</div>
  </div>
  <div class="card">
    <h3>Utility retained per dataset (TSTR gap)</h3>
    <div class="chartbox"><canvas id="tstr"></canvas></div>
    <div class="note">TSTR = train on synthetic, test on real holdout; bars show retention vs the
    real-data ceiling (TRTR), mean ± std across seeds (tooltip). ≥0.95 excellent · ≥0.90 usable.</div>
  </div>
  <div class="card">
    <h3>Tool scorecard (mean across datasets & seeds)</h3>
    <div class="scroll" id="scorecard"></div>
    <div class="note">disc. AUC = can a classifier tell synthetic from real holdout (0.5 = indistinguishable).
    Exact match = synthetic rows identical to a training row. MIA = membership-inference attack AUC (0.5 = chance).</div>
  </div>
</section>

<section id="s4">
  <h2><span class="idx">4</span>Business vignette — fixing class imbalance (fraud)</h2>
  <p class="lede">Credit-card fraud is 0.17% of rows. Train a fraud model on real data alone and it
  misses most fraud. Augmenting the real training set with synthetic minority rows lifts recall —
  quantified below per tool.</p>
  <div class="card">
    <div class="chartbox"><canvas id="vignette"></canvas></div>
    <div class="note">LightGBM recall on the untouched real holdout (fraud class), before vs after
    augmenting real training data with synthetic fraud rows to class balance. Tooltip shows precision trade-off.</div>
  </div>
</section>

<section id="s5">
  <h2><span class="idx">5</span>The privacy dial — DP on the same model</h2>
  <p class="lede">The same MOSTLY AI ARGN model trained twice: once normally, once under
  differential privacy (DP-SGD). The delta is the visible price of a formal guarantee — the knob
  a regulator can be shown.</p>
  <div class="card">
    <div class="chartbox"><canvas id="dial"></canvas></div>
    <div class="note" id="dialnote"></div>
  </div>
</section>

<section id="s6">
  <h2><span class="idx">6</span>Which tool for which job</h2>
  <div id="reco"></div>
</section>

<section id="s7">
  <h2><span class="idx">7</span>The accelerator we built</h2>
  <p class="lede">Everything above regenerates from one command. The harness (adapter-pattern
  synthesizers, config-driven experiments, append-only metric registry, this auto-report) is a
  reusable asset: adding a tool is one adapter file; adding a dataset is one catalog entry.
  Phase 2 inherits it wholesale.</p>
  <div class="tiles" id="acceltiles"></div>
</section>

<section id="s8">
  <h2><span class="idx">8</span>Phase 2 — the ask</h2>
  <p class="lede">Phase 1 proves the method on a laptop. Phase 2 funds what a laptop cannot do:
  GPU-scale models (NeMo Safe Synthesizer, full CTGAN/TVAE budgets), relational &amp; time-series
  tracks, text and Q&amp;A generation with LLMs, DP epsilon sweeps, and credentialed enterprise
  datasets — on cloud infrastructure with the same harness, registry, and report.</p>
  <ol class="reco">
    <li><b>Compute grounding:</b> Phase 1 consumed <span id="wallclock"></span> of laptop CPU for the grid so far —
        the same grid is hours on one cloud GPU node, enabling 10× the models and seeds.</li>
    <li><b>Deliverables:</b> full four-track benchmark (tabular · relational · text · Q&amp;A), DP sweep
        curves, tool recommendation per business use-case, production integration guide.</li>
    <li><b>De-risked:</b> the harness, evaluation protocol, and this reporting pipeline are already
        built and validated — Phase 2 is scale, not invention.</li>
  </ol>
</section>

</div>
<script>
const D = __DATA_JSON__;
const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
const SLOTS = ['--s1','--s2','--s3','--s4','--s5','--s6','--s7'];
const toolColor = {}; D.tools.forEach((t,i) => toolColor[t] = css(SLOTS[i % SLOTS.length]));
const L = t => D.tool_labels[t] || t;
const DL = d => D.dataset_labels[d] || d;
const ink = css('--ink'), ink2 = css('--ink2'), muted = css('--muted'),
      grid = css('--grid'), axis = css('--axis'), surface = css('--surface');
if (window.Chart) {
  Chart.defaults.font.family = 'system-ui,-apple-system,"Segoe UI",sans-serif';
  Chart.defaults.color = ink2; Chart.defaults.borderColor = grid;
  Chart.defaults.animation = false;
}
const fmt = (v,d=2) => v==null||isNaN(v) ? '—' : (+v).toFixed(d);
const roll = (m,t) => (D.rollup[m]||{})[t];
const pm = (m,t,ds,v) => { const x=((D.by_metric[m]||{})[t]||{})[ds]; return x ? x[v??'mean'] : null; };

/* ---- 1. tiles ---- */
document.getElementById('tiles').innerHTML = [
  [D.datasets.length, 'public datasets (finance · census · supply chain)'],
  [D.tools.length, 'tools & baselines'],
  [D.counts.runs, 'completed runs (tool × dataset × seed)'],
  [D.counts.metrics, 'distinct metrics in 4 families'],
  ['$0', 'licence & cloud spend'],
].map(([v,k]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');

/* ---- 2. tested ---- */
document.getElementById('tested').innerHTML =
  '<div class="card"><h3>Datasets</h3>' +
  D.datasets.map(d=>`<span class="pill">${DL(d)}</span>`).join('') +
  '<h3 style="margin-top:18px">Tools</h3>' +
  D.tools.map(t=>`<span class="pill"><span class="dot" style="background:${toolColor[t]}"></span>${L(t)}</span>`).join('') +
  '<h3 style="margin-top:18px">Method invariants</h3>' +
  ['same 80/20 stratified split per dataset','holdout never seen by any synthesizer',
   'dual evaluators (SDMetrics + mostlyai-qa)','fixed seeds for variance bands',
   'append-only registry; report regenerates from it'].map(x=>`<span class="pill">${x}</span>`).join('') +
  '</div>';

/* ---- 3a. Pareto ---- */
(function () {
  const el = document.getElementById('pareto');
  const pts = D.tools.map(t => ({t, x: roll('utility_retention', t), y: roll('mia_auc', t)}))
                     .filter(p => p.x != null && p.y != null);
  if (!pts.length) { el.closest('.card').insertAdjacentHTML('beforeend','<div class="empty">No scored runs yet.</div>'); return; }
  new Chart(el, {
    type: 'scatter',
    data: { datasets: pts.map(p => ({
      label: L(p.t), data: [{x:p.x, y:p.y}], backgroundColor: toolColor[p.t],
      pointRadius: 7, pointHoverRadius: 9, borderColor: surface, borderWidth: 2 })) },
    options: {
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'bottom', labels: { usePointStyle: true, boxHeight: 7 } },
        tooltip: { callbacks: { label: c => ` ${c.dataset.label}: utility ${fmt(c.parsed.x)} · MIA ${fmt(c.parsed.y,3)}` } },
      },
      scales: {
        x: { title: { display: true, text: 'utility retained (TSTR ÷ TRTR)' }, grid: { color: grid },
             suggestedMin: 0.5, suggestedMax: 1.05 },
        y: { title: { display: true, text: 'membership-inference AUC (0.5 = chance)' }, grid: { color: grid },
             suggestedMin: 0.45, suggestedMax: 0.65 },
      },
    },
    plugins: [{
      id: 'labels+chance',
      afterDatasetsDraw(ch) {
        const { ctx } = ch;
        const y05 = ch.scales.y.getPixelForValue(0.5);
        ctx.save();
        ctx.strokeStyle = axis; ctx.setLineDash([5,4]); ctx.beginPath();
        ctx.moveTo(ch.chartArea.left, y05); ctx.lineTo(ch.chartArea.right, y05); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = muted; ctx.font = '11.5px system-ui';
        ctx.fillText('attacker at chance', ch.chartArea.left + 6, y05 - 6);
        ctx.font = '12px system-ui'; ctx.fillStyle = ink;
        ch.data.datasets.forEach((ds, i) => {
          const m = ch.getDatasetMeta(i).data[0];
          if (m) ctx.fillText(ds.label, m.x + 10, m.y + 4);
        });
        ctx.restore();
      },
    }],
  });
})();

/* ---- 3b. TSTR retention bars ---- */
(function () {
  const el = document.getElementById('tstr');
  const M = D.by_metric['utility_retention'] || {};
  const tools = D.tools.filter(t => M[t]);
  if (!tools.length) { el.closest('.card').insertAdjacentHTML('beforeend','<div class="empty">No scored runs yet.</div>'); return; }
  new Chart(el, {
    type: 'bar',
    data: {
      labels: D.datasets.map(DL),
      datasets: tools.map(t => ({
        label: L(t), backgroundColor: toolColor[t], borderRadius: 4, borderSkipped: 'start',
        maxBarThickness: 26,
        data: D.datasets.map(ds => M[t][ds] ? M[t][ds].mean : null),
        _std: D.datasets.map(ds => M[t][ds] ? M[t][ds].std : null),
        _n: D.datasets.map(ds => M[t][ds] ? M[t][ds].n : 0),
      })),
    },
    options: {
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'bottom', labels: { usePointStyle: true, boxHeight: 7 } },
        tooltip: { callbacks: { label: c =>
          ` ${c.dataset.label}: ${fmt(c.parsed.y,3)} ± ${fmt(c.dataset._std[c.dataIndex],3)} (n=${c.dataset._n[c.dataIndex]} seeds)` } },
      },
      scales: {
        x: { grid: { display: false } },
        y: { min: 0, suggestedMax: 1.05, grid: { color: grid },
             title: { display: true, text: 'utility retained' } },
      },
    },
  });
})();

/* ---- 3c. scorecard ---- */
(function () {
  const cols = [
    ['sdm_overall','SDMetrics quality','hi',2], ['mqa_accuracy_overall','mostlyai-qa acc.','hi',2],
    ['discriminator_auc','disc. AUC →.5','mid5',3], ['utility_retention','utility retained','hi',3],
    ['mia_auc','MIA AUC →.5','mid5',3], ['exact_match_fraction','exact match','lo',4],
    ['fit_s','fit (s)','lo',0],
  ].filter(c => D.rollup[c[0]]);
  if (!cols.length) { document.getElementById('scorecard').innerHTML = '<div class="empty">No scored runs yet.</div>'; return; }
  const best = {};
  cols.forEach(([m,,dir]) => {
    const vals = D.tools.map(t => roll(m,t)).filter(v => v != null);
    if (!vals.length) return;
    best[m] = dir === 'hi' ? Math.max(...vals) : dir === 'lo' ? Math.min(...vals)
              : vals.reduce((a,b) => Math.abs(b-.5) < Math.abs(a-.5) ? b : a);
  });
  document.getElementById('scorecard').innerHTML =
    '<table><thead><tr><th>tool</th>' + cols.map(c=>`<th>${c[1]}</th>`).join('') + '</tr></thead><tbody>' +
    D.tools.map(t => `<tr><td><span class="dot" style="background:${toolColor[t]}"></span>${L(t)}</td>` +
      cols.map(([m,,dir,dec]) => {
        const v = roll(m,t);
        return `<td class="${v != null && v === best[m] ? 'best' : ''}">${fmt(v,dec)}</td>`;
      }).join('') + '</tr>').join('') + '</tbody></table>';
})();

/* ---- 4. vignette ---- */
(function () {
  const el = document.getElementById('vignette');
  const R0 = D.vignette['minority_recall_real_only'] || {}, R1 = D.vignette['minority_recall_augmented'] || {};
  const P0 = D.vignette['minority_precision_real_only'] || {}, P1 = D.vignette['minority_precision_augmented'] || {};
  const tools = D.tools.filter(t => R1[t] && R1[t]['creditcard_fraud']);
  if (!tools.length) { el.closest('.card').insertAdjacentHTML('beforeend','<div class="empty">No scored fraud runs yet.</div>'); return; }
  const g = (M,t) => M[t] && M[t]['creditcard_fraud'] ? M[t]['creditcard_fraud'].mean : null;
  const base = tools.map(t => g(R0,t)).find(v => v != null);
  new Chart(el, {
    type: 'bar',
    data: {
      labels: tools.map(L),
      datasets: [
        { label: 'real data only', data: tools.map(() => base), backgroundColor: axis,
          borderRadius: 4, borderSkipped: 'start', maxBarThickness: 30,
          _p: tools.map(t => g(P0,t)) },
        { label: 'real + synthetic minority', data: tools.map(t => g(R1,t)),
          backgroundColor: tools.map(t => toolColor[t]), borderRadius: 4, borderSkipped: 'start',
          maxBarThickness: 30, _p: tools.map(t => g(P1,t)) },
      ],
    },
    options: {
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'bottom', labels: { usePointStyle: true, boxHeight: 7 } },
        tooltip: { callbacks: { label: c =>
          ` ${c.dataset.label}: recall ${fmt(c.parsed.y,3)} · precision ${fmt(c.dataset._p[c.dataIndex],3)}` } },
      },
      scales: {
        x: { grid: { display: false } },
        y: { min: 0, max: 1, grid: { color: grid }, title: { display: true, text: 'fraud-class recall (holdout)' } },
      },
    },
  });
})();

/* ---- 5. privacy dial ---- */
(function () {
  const el = document.getElementById('dial');
  const a = 'mostlyai_argn', b = 'mostlyai_argn_dp';
  const metrics = [['utility_retention','utility retained'], ['mia_auc','MIA AUC'],
                   ['sdm_overall','SDMetrics quality']].filter(m => D.rollup[m[0]]);
  const va = metrics.map(m => roll(m[0], a)), vb = metrics.map(m => roll(m[0], b));
  if (!metrics.length || va.every(v => v == null) || vb.every(v => v == null)) {
    el.closest('.card').insertAdjacentHTML('beforeend','<div class="empty">DP pair not scored yet.</div>'); return;
  }
  new Chart(el, {
    type: 'bar',
    data: {
      labels: metrics.map(m => m[1]),
      datasets: [
        { label: L(a), data: va, backgroundColor: toolColor[a], borderRadius: 4,
          borderSkipped: 'start', maxBarThickness: 40 },
        { label: L(b), data: vb, backgroundColor: toolColor[b], borderRadius: 4,
          borderSkipped: 'start', maxBarThickness: 40 },
      ],
    },
    options: {
      maintainAspectRatio: false, indexAxis: 'y',
      plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxHeight: 7 } } },
      scales: { x: { min: 0, suggestedMax: 1.05, grid: { color: grid } },
                y: { grid: { display: false } } },
    },
  });
  const eps = D.dp_epsilon[b];
  document.getElementById('dialnote').textContent =
    (eps ? `DP budget ε = ${eps} (δ per config). ` : '') +
    'Same architecture, same data, same seeds — the only change is DP-SGD training. ' +
    'The utility give-up buys a formal, provable privacy guarantee.';
})();

/* ---- 6. recommendations ---- */
(function () {
  const rows = [];
  const bestBy = m => { const r = D.rollup[m] || {}; const e = Object.entries(r); if (!e.length) return null;
    return e.sort((x,y) => y[1]-x[1])[0][0]; };
  const fid = bestBy('sdm_overall'), util = bestBy('utility_retention');
  if (fid)  rows.push(['Analytics-ready stand-in data (dashboards, exploration)', fid,
                       'highest joint-distribution fidelity across datasets']);
  if (util) rows.push(['ML training-data augmentation / TSTR', util,
                       'highest utility retention vs real-data ceiling']);
  if ((D.rollup['mia_auc']||{})['mostlyai_argn_dp'] != null)
    rows.push(['Regulated sharing needing a provable guarantee', 'mostlyai_argn_dp',
               'formal DP budget; the dial in §5']);
  if (D.vignette['minority_recall_lift'])
    rows.push(['Class-imbalance rebalancing (fraud-like problems)',
               Object.entries(D.vignette['minority_recall_lift'])
                 .map(([t,v]) => [t, v['creditcard_fraud'] ? v['creditcard_fraud'].mean : -1])
                 .sort((a,b) => b[1]-a[1])[0][0],
               'largest minority-recall lift in the vignette']);
  document.getElementById('reco').innerHTML = rows.length
    ? '<div class="card"><table><thead><tr><th>job</th><th style="text-align:left">tool</th><th style="text-align:left">why (from the data)</th></tr></thead><tbody>'
      + rows.map(([j,t,w]) => `<tr><td style="text-align:left;white-space:normal">${j}</td>`
        + `<td style="text-align:left"><span class="dot" style="background:${toolColor[t]}"></span>${L(t)}</td>`
        + `<td style="text-align:left;white-space:normal;color:var(--ink2)">${w}</td></tr>`).join('')
      + '</tbody></table></div>'
    : '<div class="empty">Recommendations appear once runs are scored.</div>';
})();

/* ---- 7. accelerator tiles ---- */
document.getElementById('acceltiles').innerHTML = [
  ['1 file', 'to add a new synthesizer (adapter pattern)'],
  ['1 entry', 'to add a dataset (catalog.yaml)'],
  ['1 command', 'to regenerate this whole report'],
  [D.counts.rows.toLocaleString(), 'metric rows in the registry'],
].map(([v,k]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');

/* ---- 8. wallclock ---- */
document.getElementById('wallclock').textContent =
  D.wallclock_total_h ? `${D.wallclock_total_h} h` : '(pending)';
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
def make_pdf() -> None:
    import shutil
    edge = (shutil.which("msedge")
            or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not Path(edge).exists():
        print("  (Edge not found — skipping PDF; HTML is complete)")
        return
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [edge, "--headless=new", "--disable-gpu",
           f"--print-to-pdf={PDF_OUT}", "--no-pdf-header-footer",
           "--virtual-time-budget=8000", HTML_OUT.resolve().as_uri()]
    try:
        subprocess.run(cmd, check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"  pdf  -> {PDF_OUT.relative_to(BENCH)} ({PDF_OUT.stat().st_size:,} bytes)")
    except Exception as e:
        print(f"  (PDF generation failed: {e} — HTML is complete)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    df = load_registry()
    payload = build_payload(df)
    chartjs = (ASSETS / "chart.umd.min.js").read_text(encoding="utf-8")
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(render_html(payload, chartjs), encoding="utf-8")
    print(f"  html -> {HTML_OUT.relative_to(BENCH)} "
          f"({payload['counts']['runs']} runs, {payload['counts']['rows']} metric rows)")
    if not args.no_pdf:
        make_pdf()


if __name__ == "__main__":
    main()
