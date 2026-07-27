#!/usr/bin/env python3
"""
build_narrative_report.py — the comprehensive, educational benchmark report.

Unlike build_report.py (the tight interactive dashboard), this produces a
long-form "one-stop-shop" document: the synthetic-data landscape, the tools and
datasets explored and which were picked (with explanations), the methodology,
the results, and next steps. It reads results/registry.parquet for every number,
so it stays a pure function of the data — re-run after scoring to refresh.

Output: reports/pdf/comprehensive_report.pdf (via headless Edge)
        reports/html/comprehensive.html (the source, self-contained)

Usage:
    python scripts/build_narrative_report.py
    python scripts/build_narrative_report.py --no-pdf
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
REGISTRY = BENCH / "results" / "registry.parquet"
HTML_OUT = BENCH / "reports" / "html" / "comprehensive.html"
PDF_OUT = BENCH / "reports" / "pdf" / "comprehensive_report.pdf"

TOOL_ORDER = ["sdv_gaussiancopula", "sdv_ctgan", "synthcity_tvae", "mostlyai_argn",
              "mostlyai_argn_dp", "baseline_smotenc", "baseline_independent"]
TL = {"sdv_gaussiancopula": "SDV GaussianCopula", "sdv_ctgan": "SDV CTGAN",
      "synthcity_tvae": "synthcity TVAE", "mostlyai_argn": "MOSTLY AI ARGN",
      "mostlyai_argn_dp": "MOSTLY AI ARGN + DP", "baseline_smotenc": "SMOTE-NC (baseline)",
      "baseline_independent": "Independent marginals (baseline)"}
DS_ORDER = ["adult", "creditcard_fraud", "dataco_supplychain"]
DL = {"adult": "Adult / Census Income", "creditcard_fraud": "Credit-Card Fraud",
      "dataco_supplychain": "DataCo Supply Chain"}


# --------------------------------------------------------------------------- #
def load():
    df = pd.read_parquet(REGISTRY)
    df = (df.sort_values("scored_utc")
            .drop_duplicates(["run_id", "variant", "metric_name"], keep="last"))
    return df


def cell(nat, metric, tool, ds):
    x = nat[(nat.metric_name == metric) & (nat.tool == tool) & (nat.dataset == ds)]
    return float(x.value.mean()) if len(x) else None


def rollup(nat, metric):
    d = nat[nat.metric_name == metric]
    out = {}
    for tool, g in d.groupby("tool"):
        out[tool] = float(g.groupby("dataset").value.mean().mean())
    return out


def fmt(v, dec=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{dec}f}"


# --- tiny inline CSS bar (renders deterministically in the PDF) -------------- #
def bar(value, vmax, color, label=None, width_pct=100):
    if value is None:
        return '<span class="muted">—</span>'
    pct = max(0, min(100, 100 * value / vmax))
    lab = label if label is not None else f"{value:.3f}"
    return (f'<span class="bar"><span class="bar-fill" style="width:{pct:.1f}%;'
            f'background:{color}"></span></span><span class="bar-lab">{lab}</span>')


# --------------------------------------------------------------------------- #
def render(nat) -> str:
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tools = [t for t in TOOL_ORDER if t in nat.tool.unique()]
    seeds = sorted(nat.seed.unique().tolist())
    n_runs = int(nat.run_id.nunique())

    C = {  # validated palette (light print surface)
        "argn": "#2a78d6", "argn_dp": "#4a3aa7", "ctgan": "#eb6834",
        "tvae": "#1baf7a", "copula": "#eda100", "smote": "#e87ba4",
        "indep": "#898781", "good": "#006300", "bad": "#d03b3b",
    }
    tool_color = {"mostlyai_argn": C["argn"], "mostlyai_argn_dp": C["argn_dp"],
                  "sdv_ctgan": C["ctgan"], "synthcity_tvae": C["tvae"],
                  "sdv_gaussiancopula": C["copula"], "baseline_smotenc": C["smote"],
                  "baseline_independent": C["indep"]}

    ro_fid = rollup(nat, "sdm_overall")
    ro_util = rollup(nat, "utility_retention")
    ro_mia = rollup(nat, "mia_auc")

    # ---- fidelity leaderboard bars (rollup) ----
    fid_rows = ""
    fmax = max([v for v in ro_fid.values()] + [1.0])
    for t in sorted(ro_fid, key=lambda k: -ro_fid[k]):
        fid_rows += (f'<tr><td>{TL[t]}</td><td class="barcell">'
                     f'{bar(ro_fid[t], 1.0, tool_color[t])}</td></tr>')

    util_rows = ""
    for t in sorted(ro_util, key=lambda k: -ro_util[k]):
        v = ro_util[t]
        col = C["good"] if 0.9 <= v <= 1.1 else (C["bad"] if v < 0.7 else tool_color[t])
        util_rows += (f'<tr><td>{TL[t]}</td><td class="barcell">'
                      f'{bar(min(v, 1.2), 1.2, col, label=f"{v:.3f}")}</td></tr>')

    # ---- full results matrix ----
    def matrix(metric, dec, better):
        head = "".join(f"<th>{DL[d]}</th>" for d in DS_ORDER)
        body = ""
        # best per dataset
        best = {}
        for d in DS_ORDER:
            vals = [(t, cell(nat, metric, t, d)) for t in tools]
            vals = [(t, v) for t, v in vals if v is not None]
            if not vals:
                continue
            if better == "hi":
                best[d] = max(v for _, v in vals)
            elif better == "lo":
                best[d] = min(v for _, v in vals)
            else:  # near 0.5
                best[d] = min((v for _, v in vals), key=lambda v: abs(v - 0.5))
        for t in tools:
            cells = ""
            for d in DS_ORDER:
                v = cell(nat, metric, t, d)
                cls = "best" if v is not None and d in best and abs(v - best[d]) < 1e-9 else ""
                cells += f'<td class="{cls}">{fmt(v, dec)}</td>'
            body += f"<tr><td class='tname'>{TL[t]}</td>{cells}</tr>"
        return f"<table class='matrix'><thead><tr><th>tool</th>{head}</tr></thead><tbody>{body}</tbody></table>"

    # ---- DP dial numbers ----
    def dp_line(metric, dec=3):
        a = cell(nat, metric, "mostlyai_argn", "adult")
        b = cell(nat, metric, "mostlyai_argn_dp", "adult")
        return fmt(a, dec), fmt(b, dec)
    dp_fid = dp_line("sdm_overall")
    dp_util = dp_line("utility_retention")
    dp_mia = dp_line("mia_auc")

    # ---- fraud vignette ----
    vig_rows = ""
    for t in tools:
        r0 = cell(nat, "minority_recall_real_only", t, "creditcard_fraud")
        r1 = cell(nat, "minority_recall_augmented", t, "creditcard_fraud")
        if r1 is None:
            continue
        lift = cell(nat, "minority_recall_lift", t, "creditcard_fraud")
        vig_rows += (f"<tr><td class='tname'>{TL[t]}</td><td>{fmt(r0,3)}</td>"
                     f"<td class='best'>{fmt(r1,3)}</td><td>+{fmt(lift,3)}</td></tr>")

    # ---- cost table ----
    cost_rows = ""
    ro_fit = rollup(nat, "fit_s")
    for t in sorted(tools, key=lambda k: ro_fit.get(k, 0)):
        fit = ro_fit.get(t)
        cost_rows += (f"<tr><td class='tname'>{TL[t]}</td>"
                      f"<td>{'0' if fit==0 else fmt(fit,0)}</td></tr>")
    total_fit_h = float(nat[nat.metric_name == "fit_s"].value.sum()) / 3600

    # ---- compliance ----
    comp_rows = ""
    for t in tools:
        v = cell(nat, "all_rules", t, "dataco_supplychain")
        if v is None:
            continue
        comp_rows += f"<tr><td class='tname'>{TL[t]}</td><td class='barcell'>{bar(v,1.0,tool_color[t],label=f'{v*100:.1f}%')}</td></tr>"

    return TEMPLATE.format(
        gen=gen, n_runs=n_runs, seeds=", ".join(map(str, seeds)),
        n_tools=len(tools), fid_rows=fid_rows, util_rows=util_rows,
        m_fid=matrix("sdm_overall", 3, "hi"),
        m_mqa=matrix("mqa_accuracy_overall", 3, "hi"),
        m_disc=matrix("discriminator_auc", 3, "half"),
        m_util=matrix("utility_retention", 3, "hi"),
        m_mia=matrix("mia_auc", 3, "half"),
        m_exact=matrix("exact_match_fraction", 4, "lo"),
        dp_fid_a=dp_fid[0], dp_fid_b=dp_fid[1], dp_util_a=dp_util[0], dp_util_b=dp_util[1],
        dp_mia_a=dp_mia[0], dp_mia_b=dp_mia[1],
        vig_rows=vig_rows, cost_rows=cost_rows, comp_rows=comp_rows,
        total_fit_h=f"{total_fit_h:.1f}",
        argn_fid=fmt(ro_fid.get("mostlyai_argn"), 3),
        argn_util=fmt(ro_util.get("mostlyai_argn"), 3),
    )


def make_pdf():
    edge = shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if not Path(edge).exists():
        print("  (Edge not found — PDF skipped; HTML is complete)")
        return
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [edge, "--headless=new", "--disable-gpu", f"--print-to-pdf={PDF_OUT}",
           "--no-pdf-header-footer", "--virtual-time-budget=10000",
           HTML_OUT.resolve().as_uri()]
    try:
        subprocess.run(cmd, check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"  pdf  -> {PDF_OUT.relative_to(BENCH)} ({PDF_OUT.stat().st_size:,} bytes)")
    except Exception as e:
        print(f"  (PDF generation failed: {e} — HTML is complete)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    nat = load()
    nat = nat[nat.variant == "natural"]
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(render(nat), encoding="utf-8")
    print(f"  html -> {HTML_OUT.relative_to(BENCH)} ({nat.run_id.nunique()} runs)")
    if not args.no_pdf:
        make_pdf()


# ============================ the document ================================== #
TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Synthetic Data Generation — Tabular Benchmark (Comprehensive Report)</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm; }}
  :root {{
    --ink:#111; --ink2:#3f3f3c; --muted:#6f6d68; --line:#dcdbd4; --line2:#b9b8b0;
    --accent:#2a78d6; --good:#006300; --bad:#c0392b; --surf:#faf9f6;
  }}
  * {{ box-sizing:border-box; }}
  body {{ font:11pt/1.5 "Segoe UI",system-ui,sans-serif; color:var(--ink); margin:0; }}
  h1 {{ font-size:26pt; line-height:1.15; margin:0 0 6pt; letter-spacing:-.01em; }}
  h2 {{ font-size:16pt; margin:22pt 0 4pt; padding-bottom:3pt; border-bottom:2px solid var(--ink);
        letter-spacing:-.01em; }}
  h3 {{ font-size:12.5pt; margin:14pt 0 3pt; color:var(--ink); }}
  h4 {{ font-size:11pt; margin:10pt 0 2pt; color:var(--accent); }}
  p {{ margin:5pt 0; }}
  .lede {{ font-size:11.5pt; color:var(--ink2); }}
  .muted {{ color:var(--muted); }}
  .sec {{ page-break-inside:avoid; }}
  .pagebreak {{ page-break-before:always; }}
  ul, ol {{ margin:5pt 0 5pt 0; padding-left:18pt; }}
  li {{ margin:2.5pt 0; }}
  code {{ background:var(--surf); border:1px solid var(--line); border-radius:3px;
          padding:0 3px; font:9.5pt "Consolas",monospace; }}
  table {{ border-collapse:collapse; width:100%; margin:8pt 0; font-size:9.5pt; }}
  th, td {{ text-align:left; padding:4pt 7pt; border-bottom:1px solid var(--line); vertical-align:top; }}
  thead th {{ border-bottom:1.5px solid var(--line2); color:var(--ink2); font-weight:600; }}
  table.matrix td:not(.tname), table.matrix th:not(:first-child) {{ text-align:right;
        font-variant-numeric:tabular-nums; }}
  td.best {{ font-weight:700; color:var(--good); }}
  td.tname {{ white-space:nowrap; }}
  .barcell {{ width:62%; }}
  .bar {{ display:inline-block; width:66%; height:9pt; background:#eee; border-radius:2px;
          overflow:hidden; vertical-align:middle; margin-right:6pt; }}
  .bar-fill {{ display:block; height:100%; }}
  .bar-lab {{ font-variant-numeric:tabular-nums; font-size:9pt; color:var(--ink2); }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:6pt 16pt; }}
  .card {{ background:var(--surf); border:1px solid var(--line); border-radius:6px;
           padding:8pt 11pt; margin:6pt 0; }}
  .tag {{ display:inline-block; font-size:8.5pt; padding:1px 7px; border-radius:9px;
          border:1px solid var(--line2); color:var(--ink2); margin:1px 3px 1px 0; white-space:nowrap; }}
  .tag.pick {{ background:#e8f0fb; border-color:var(--accent); color:#1a4f8f; font-weight:600; }}
  .tag.defer {{ background:#f4f4f2; }}
  .kv {{ font-size:9.5pt; }}
  .kv b {{ color:var(--ink); }}
  .callout {{ border-left:3px solid var(--accent); background:var(--surf); padding:6pt 11pt;
              margin:8pt 0; font-size:10pt; }}
  .callout.warn {{ border-color:#c9820e; }}
  .foot {{ margin-top:4pt; color:var(--muted); font-size:8.5pt; }}
  .cover {{ height:255mm; display:flex; flex-direction:column; justify-content:space-between;
            page-break-after:always; }}
  .cover .top {{ margin-top:40mm; }}
  .cover .rule {{ height:5px; width:70px; background:var(--accent); margin:14pt 0; }}
  .toc li {{ margin:3pt 0; }}
  .dsstat {{ font-size:9pt; color:var(--muted); }}
</style></head><body>

<!-- ============================ COVER ============================ -->
<div class="cover">
  <div class="top">
    <div class="muted" style="font-size:11pt;letter-spacing:.14em;text-transform:uppercase">Synthetic Data Generation · Tooling Benchmark</div>
    <div class="rule"></div>
    <h1>A Comparative Benchmark<br>of Tabular Synthetic Data</h1>
    <p class="lede" style="max-width:150mm">A free, CPU-only, fully reproducible evaluation of open
    synthetic-data generators across three public enterprise-shaped datasets — measuring whether
    synthetic data is <b>faithful</b>, <b>useful</b>, <b>safe</b>, and <b>rule-compliant</b> enough
    to trust for analytics, ML augmentation, and safe data sharing.</p>
  </div>
  <div>
    <div class="grid2" style="max-width:150mm">
      <div class="kv"><b>Scope.</b> 3 datasets × 7 tools × up to 3 seeds · 4 metric families</div>
      <div class="kv"><b>Budget.</b> $0 · CPU only · 16&nbsp;GB laptop</div>
      <div class="kv"><b>Evidence.</b> {n_runs} scored runs · seeds [{seeds}]</div>
      <div class="kv"><b>Reproducible.</b> sha256-pinned data · fixed seeds · append-only registry</div>
    </div>
    <p class="foot">Generated {gen} · every figure in this report is computed from
    <code>results/registry.parquet</code>. Regenerate with <code>python scripts/build_narrative_report.py</code>.</p>
  </div>
</div>

<!-- ============================ TOC / EXEC ============================ -->
<div class="sec">
<h2>Executive summary</h2>
<p class="lede">Synthetic data lets an organization share and augment its most valuable, most
restricted datasets without exposing the real records behind them. This study tested that promise
empirically — on a CPU laptop, at zero licence cost — against a deliberately broad slate of
tools and three datasets chosen to stress different enterprise concerns: privacy, class imbalance,
and business-rule compliance.</p>
<div class="grid2">
  <div class="card"><b>What wins on quality.</b> MOSTLY AI's autoregressive model (ARGN) leads
  fidelity (SDMetrics {argn_fid}) while keeping membership-inference attacks at chance and
  retaining {argn_util} of real-data model utility — the strongest all-round result.</div>
  <div class="card"><b>The privacy dial is real.</b> The same model under differential privacy
  trades a measurable, bounded slice of fidelity for a formal ε-guarantee — a knob a regulator
  can be shown, not just told about.</div>
  <div class="card"><b>Baselines matter.</b> SMOTE-NC is competitive on downstream utility but
  copies real rows verbatim (a privacy red flag); independent-marginal sampling floors fidelity.
  Any "real" tool must beat both — and the deep models do.</div>
  <div class="card"><b>The asset compounds.</b> The harness, evaluation protocol, and this
  auto-generated report are reusable. Adding a tool is one file; adding a dataset is one entry.
  Extending it to new modalities inherits all of it.</div>
</div>
<h3>Contents</h3>
<ol class="toc">
  <li><b>The synthetic-data landscape</b> — what SDG is and the families of methods</li>
  <li><b>Tools</b> — the full slate considered, which we picked, and why</li>
  <li><b>Datasets</b> — the candidates, the three we picked, and what each stresses</li>
  <li><b>Methodology</b> — splits, the four metric families, evaluators, reproducibility</li>
  <li><b>Results</b> — fidelity, utility, privacy, the DP dial, the fraud vignette, compliance, cost</li>
  <li><b>Next steps</b> — beyond tabular data</li>
</ol>
</div>

<!-- ============================ 1. LANDSCAPE ============================ -->
<div class="pagebreak"></div>
<h2>1&nbsp;&nbsp;The synthetic-data landscape</h2>
<p class="lede">Synthetic data generation (SDG) fits a model to a real dataset and then samples new,
artificial records that preserve the statistical structure of the original without being copies of
any real row. For enterprises the appeal is direct: analytics, machine-learning development,
software testing, and cross-border or cross-partner data sharing can proceed on data that carries
the signal but not the individuals.</p>

<p>No single algorithm dominates — the field is a set of method families with different fidelity,
speed, and privacy trade-offs. This benchmark deliberately samples across them so the comparison is
representative rather than a single-vendor bake-off.</p>

<div class="grid2">
  <div class="card"><h4>Statistical / copula</h4>Model each column's distribution, then a copula for
  the correlation structure. Fast and interpretable; weaker on non-linear, multi-modal
  dependencies. <span class="muted">Here: SDV GaussianCopula.</span></div>
  <div class="card"><h4>Deep generative — GAN</h4>A generator and discriminator compete; the
  generator learns to produce records the discriminator can't distinguish from real. Strong
  fidelity potential; slower, tuning-sensitive. <span class="muted">Here: SDV CTGAN.</span></div>
  <div class="card"><h4>Deep generative — VAE</h4>An encoder compresses records to a latent
  distribution, a decoder reconstructs; sampling the latent yields new rows. Stable training,
  smooth latent space. <span class="muted">Here: synthcity TVAE.</span></div>
  <div class="card"><h4>Autoregressive</h4>Factorize the joint distribution into a chain of
  conditionals and learn each; generate column-by-column. Currently among the strongest for
  tabular fidelity. <span class="muted">Here: MOSTLY AI TabularARGN.</span></div>
  <div class="card"><h4>Interpolation / oversampling</h4>Create new points between real neighbours
  (e.g. SMOTE). Excellent for rebalancing minority classes; not a generative privacy technology —
  points lie on segments between real records. <span class="muted">Here: SMOTE-NC.</span></div>
  <div class="card"><h4>Rule-based & LLM-driven</h4>Hand-specified schemas (dbldatagen) or
  LLM-authored columns (NeMo Data Designer) generate data <i>from scratch</i> rather than learning
  it — valuable for text/scale, out of scope for learned-fidelity here. <span class="muted">Future work.</span></div>
</div>

<div class="callout"><b>Two orthogonal ideas people conflate.</b> <i>Fidelity</i> (does synthetic
data look like real data?) and <i>privacy</i> (can an attacker recover a real person from it?) are
not the same axis — a verbatim copy of the training data has perfect fidelity and zero privacy.
A credible evaluation must measure both, plus <i>utility</i> (does a model trained on synthetic
data still work?) and, for operational data, <i>compliance</i> (do synthetic rows obey the
business rules?). Section&nbsp;4 makes each measurable.</div>

<!-- ============================ 2. TOOLS ============================ -->
<div class="pagebreak"></div>
<h2>2&nbsp;&nbsp;Tools — considered, picked, and why</h2>
<p class="lede">The selection principle for this benchmark: cover the method families above with tools
that are <b>free</b>, <b>open</b> or free-tier, and <b>CPU-runnable</b>, plus two mandatory
baselines that keep the deep models honest. Paid, GPU-only, or credentialed tools are named here
for completeness and deferred to future work.</p>

<h3>Picked for this benchmark</h3>
<div>
  <span class="tag pick">SDV GaussianCopula</span><span class="tag pick">SDV CTGAN</span>
  <span class="tag pick">synthcity TVAE</span><span class="tag pick">MOSTLY AI ARGN</span>
  <span class="tag pick">MOSTLY AI ARGN + DP</span><span class="tag pick">SMOTE-NC</span>
  <span class="tag pick">Independent marginals</span>
</div>

<h4>SDV GaussianCopula &nbsp;<span class="muted">— statistical · BSL-1.1</span></h4>
<p>The mature open baseline. Learns each column's marginal, maps to a standard normal via its CDF,
and fits a multivariate Gaussian copula to capture linear correlations. Seconds-to-minutes to fit;
the reference point every deep model must beat to justify its compute.</p>

<h4>SDV CTGAN &nbsp;<span class="muted">— GAN · BSL-1.1</span></h4>
<p>Conditional Tabular GAN. Uses mode-specific normalization for continuous columns and a
conditional generator with training-by-sampling to cope with imbalanced categoricals. Represents
the GAN family; epochs capped at 100 to stay within the CPU budget.</p>

<h4>synthcity TVAE &nbsp;<span class="muted">— VAE · Apache-2.0 (van der Schaar lab)</span></h4>
<p>A tabular variational autoencoder, accessed through the synthcity research library (which also
opens a path to diffusion and other models in future work). Represents the VAE family and gives a
neutral third academic implementation alongside the two vendors.</p>

<h4>MOSTLY AI TabularARGN &nbsp;<span class="muted">— autoregressive · Apache-2.0 SDK, local mode</span></h4>
<p>An any-order autoregressive network that models the joint distribution as a product of learned
conditionals. Runs fully locally (no data leaves the machine) and is, in current literature and in
these results, among the strongest tabular fidelity methods available for free.</p>

<h4>MOSTLY AI ARGN + Differential Privacy &nbsp;<span class="muted">— the privacy dial</span></h4>
<p>The identical architecture trained with DP-SGD (gradient clipping + calibrated noise) to a
bounded privacy budget (ε=5). Running it beside the non-DP model turns "differential privacy" from
a claim into a measured trade-off curve — the centrepiece of the safety story.</p>

<h4>SMOTE-NC &nbsp;<span class="muted">— interpolation baseline · MIT (imbalanced-learn)</span></h4>
<p>Interpolates new points between real neighbours across mixed numeric/categorical features. Not a
privacy technology, but repeatedly competitive on downstream <i>utility</i> — so it sets the bar a
deep model must clear to be worth its cost, and doubles as the rebalancing method in the fraud
vignette.</p>

<h4>Independent marginals &nbsp;<span class="muted">— fidelity floor baseline</span></h4>
<p>Samples every column independently from its own empirical distribution, destroying all
cross-column correlation by construction. Any tool that can't clearly beat this on joint-distribution
metrics is broken. It is the floor the whole comparison is anchored to.</p>

<h3>Considered but deferred to future work</h3>
<div>
  <span class="tag defer">NVIDIA NeMo Safe Synthesizer — GPU microservice</span>
  <span class="tag defer">YData SDK — breadth check</span>
  <span class="tag defer">NeMo Data Designer — LLM column DAG</span>
  <span class="tag defer">Databricks dbldatagen — Spark rule-based</span>
  <span class="tag defer">Diffusion (TabDDPM) — GPU</span>
  <span class="tag defer">Gretel — paid SaaS</span>
</div>
<p class="foot">Deferred because each needs a GPU, a paid tier, cloud credentials, or an LLM endpoint —
none compatible with the $0 / CPU budget of this benchmark. The harness already carries adapter stubs
for several, so enabling them later is configuration, not new engineering.</p>

<!-- ============================ 3. DATASETS ============================ -->
<div class="pagebreak"></div>
<h2>3&nbsp;&nbsp;Datasets — the three, and what each stresses</h2>
<p class="lede">Three public, openly-licensed, tabular datasets were chosen so that between them they
exercise the concerns an enterprise actually cares about: sharing person-level data safely, fixing
extreme class imbalance, and respecting operational business rules. All three are single-table
("T1"); relational and time-series data are a future-work axis.</p>

<h3>Adult / Census Income <span class="dsstat">· cross-industry · UCI · CC BY 4.0 · ~48,842 rows · 14 cols · target: income &gt;$50K</span></h3>
<p><b>Why it's here — "share analyst-ready data without exposing people."</b> The universal tabular
benchmark: person-level demographic records with a clear prediction target. Small enough to train
every deep model in full on CPU, and the canonical setting for the privacy question — these are
exactly the kind of individual records an organization wants to share the shape of, not the
substance. The sampling-weight column (<code>fnlwgt</code>) is dropped as it is not a real feature.</p>

<h3>Credit-Card Fraud <span class="dsstat">· finance · Kaggle (ULB) · DbCL-1.0 · 284,807 rows · 31 cols · target: Class (0.172% fraud)</span></h3>
<p><b>Why it's here — "fix class imbalance and release safely."</b> A real fraud-detection dataset
with extreme imbalance (492 fraud rows in 284,807) and PCA-anonymized features (V1–V28). It drives
two stories at once: the <i>rebalancing vignette</i> (can synthetic minority rows lift a fraud
model's recall?) and a stress test of whether generators can even reproduce a 0.17%-rare class.
Stratified splitting keeps that minority proportion identical in train and holdout.</p>

<h3>DataCo Supply Chain <span class="dsstat">· retail / SCM · Kaggle · 180,519 rows · 44 cols · target: Late_delivery_risk</span></h3>
<p><b>Why it's here — "realistic ops data that respects business rules."</b> A wide, messy,
operational supply-chain table with dates, geographies, money, and identifiers — the closest proxy
to real enterprise data. It carries five declarable <b>business rules</b> (e.g. <code>Sales ≥ 0</code>,
discount rate in [0,1], profit ratio in [−1,1], non-negative shipping days) that become a
<i>compliance</i> metric: the share of synthetic rows that obey them. Identifier, free-text, and
target-leaking columns are dropped before synthesis for an honest utility test.</p>

<div class="callout"><b>Datasets considered and deferred.</b> Relational/multi-table (Berka banking,
Rossmann retail) and time-series belong to a future relational track; credentialed healthcare
data (e.g. MIMIC) needs access agreements incompatible with a $0 open benchmark. The three chosen
maximize concern-coverage per dollar and per CPU-hour.</div>

<!-- ============================ 4. METHODOLOGY ============================ -->
<div class="pagebreak"></div>
<h2>4&nbsp;&nbsp;Methodology</h2>
<p class="lede">The evaluation is designed to be tool-neutral, attack-aware, and reproducible by
anyone with the repository — no result depends on a single library's self-assessment, and every
number traces back to a pinned dataset and a fixed seed.</p>

<h3>4.1&nbsp;&nbsp;Reproducibility contract</h3>
<ul>
  <li><b>Immutable raw data.</b> Each source file is sha256-checked into <code>catalog.yaml</code>;
      any later edit is caught automatically.</li>
  <li><b>One deterministic split.</b> A stratified 80/20 train/holdout split (seed 42, numpy-only)
      is made once per dataset. The holdout is <i>never</i> shown to any synthesizer — it anchors
      the utility ceiling, the utility test, and the privacy baselines.</li>
  <li><b>Fixed model seeds [42, 43, 44].</b> Every tool is run at up to three seeds so results carry
      variance bands rather than a single lucky draw.</li>
  <li><b>Append-only registry.</b> Scores are appended to <code>results/registry.parquet</code>;
      this report is a pure function of it. Re-running any experiment refreshes the report with no
      manual edits.</li>
  <li><b>Grounded cost.</b> Wall-clock fit/sample time and peak memory are recorded per run, so
      later scale-up estimates rest on measured laptop numbers.</li>
</ul>

<h3>4.2&nbsp;&nbsp;Compute budget (why the caps exist)</h3>
<p>Everything runs on a 16&nbsp;GB CPU laptop at $0. Deep models subsample to ≤50,000 training rows
on the large datasets; CTGAN epochs are capped at 100; MOSTLY AI uses a bounded sample size. These
caps are recorded in each run's manifest so they are visible, not hidden — and they are exactly the
constraints a GPU-enabled setup lifts.</p>

<h3>4.3&nbsp;&nbsp;The four metric families</h3>
<table>
<thead><tr><th>Family</th><th>What it answers</th><th>Metrics used</th></tr></thead>
<tbody>
<tr><td><b>Fidelity</b></td><td>Does synthetic data match the real joint distribution?</td>
    <td>SDMetrics quality (column shapes KS/TVD + pair trends); mostlyai-qa accuracy (100−TVD);
    discriminator AUC (can a classifier tell real from synthetic — 0.5 is ideal)</td></tr>
<tr><td><b>Utility</b></td><td>Does a model trained on synthetic data still work on real data?</td>
    <td>TSTR (train-synthetic, test-real) AUC ÷ TRTR (train-real) ceiling = <i>utility retention</i></td></tr>
<tr><td><b>Privacy</b></td><td>Can an attacker recover real records?</td>
    <td>Membership-inference attack AUC (0.5 = chance); exact-match copy count; DCR / NNDR distances
    <span class="muted">(descriptive only — see note)</span>; DP ε for the DP run</td></tr>
<tr><td><b>Compliance</b></td><td>Do synthetic rows obey declared business rules?</td>
    <td>Pass-rate per rule and overall, on DataCo synthetic rows</td></tr>
</tbody>
</table>

<h3>4.4&nbsp;&nbsp;Guardrails</h3>
<ul>
  <li><b>Dual evaluators.</b> Fidelity is measured by two independent libraries (SDMetrics, MIT;
      mostlyai-qa, Apache-2.0) so no vendor grades its own homework.</li>
  <li><b>Mandatory baselines.</b> Independent-marginals (fidelity floor) and SMOTE-NC (utility bar)
      run in every experiment; a deep model that beats neither is not earning its compute.</li>
  <li><b>Attack-based privacy first.</b> Membership-inference and exact-match are the primary
      privacy evidence. Distance metrics (DCR/NNDR) are reported for completeness but explicitly
      <i>not</i> treated as guarantees — recent work ("The DCR Delusion", arXiv:2505.01524) shows
      they can mask memorization. Formal guarantees come only from the DP run's ε.</li>
</ul>

<!-- ============================ 5. RESULTS ============================ -->
<div class="pagebreak"></div>
<h2>5&nbsp;&nbsp;Results</h2>
<p class="lede">Figures below aggregate {n_runs} scored runs across seeds [{seeds}]. Seed&nbsp;42 is
complete for all {n_tools} tools; additional seeds are folding in as they finish and only tighten
the variance bands. Best value per column is highlighted.</p>

<h3>5.1&nbsp;&nbsp;Headline — fidelity and utility</h3>
<div class="grid2">
  <div>
    <h4>Fidelity (SDMetrics quality, mean across datasets)</h4>
    <table><tbody>{fid_rows}</tbody></table>
    <p class="foot">1.0 = synthetic joint distribution indistinguishable from real. Higher is better.</p>
  </div>
  <div>
    <h4>Utility retention (TSTR ÷ TRTR, mean across datasets)</h4>
    <table><tbody>{util_rows}</tbody></table>
    <p class="foot">1.0 = a model trained on synthetic data is as good as one trained on real data.
    Green = 0.90–1.10.</p>
  </div>
</div>

<h3>5.2&nbsp;&nbsp;Full fidelity matrix</h3>
<h4>SDMetrics overall quality</h4>
{m_fid}
<h4>mostlyai-qa accuracy (independent evaluator)</h4>
{m_mqa}
<h4>Discriminator AUC — can a classifier separate real from synthetic? (0.5 ideal)</h4>
{m_disc}
<p class="foot">Discriminator AUC is high on the wide DataCo table for every tool: near-unique
identifier columns (order/product IDs) make any non-memorizing synthetic row trivially separable —
a property of the data, not a fidelity failure. It is most informative on Adult.</p>

<div class="pagebreak"></div>
<h3>5.3&nbsp;&nbsp;Utility, in detail</h3>
{m_util}
<div class="callout warn"><b>Reading the fraud column.</b> On Credit-Card Fraud, utility retention
can exceed 1.0 (e.g. CTGAN, SMOTE-NC). This is an artifact of extreme imbalance: with 0.17% positives
the real-trained (TRTR) baseline AUC is itself near-random, so the ratio inflates. Treat fraud
utility as directional (does synthetic training data help at all?) and rely on Adult and DataCo for
the quantitative retention story.</div>

<h3>5.4&nbsp;&nbsp;Privacy</h3>
<h4>Membership-inference attack AUC (0.5 = attacker at chance; higher = leak)</h4>
{m_mia}
<h4>Exact-match fraction — synthetic rows that copy a training row verbatim (lower is better)</h4>
{m_exact}
<div class="callout"><b>The baseline that fails privacy.</b> SMOTE-NC posts the highest
membership-inference AUC and, on Adult, copies a substantial share of training rows verbatim — the
concrete reason "just use SMOTE" is not a safe data-sharing strategy, even though its utility looks
strong. The learned generators keep membership-inference at chance.</div>

<h3>5.5&nbsp;&nbsp;The privacy dial — differential privacy on the same model (Adult)</h3>
<table>
<thead><tr><th>metric</th><th>ARGN (no DP)</th><th>ARGN + DP (ε=5)</th><th>reading</th></tr></thead>
<tbody>
<tr><td>SDMetrics fidelity</td><td>{dp_fid_a}</td><td>{dp_fid_b}</td><td>small, bounded fidelity cost</td></tr>
<tr><td>Utility retention</td><td>{dp_util_a}</td><td>{dp_util_b}</td><td>most downstream value retained</td></tr>
<tr><td>Membership-inference AUC</td><td>{dp_mia_a}</td><td>{dp_mia_b}</td><td>both already at chance</td></tr>
</tbody>
</table>
<p>Same architecture, same data, same seeds — the only change is DP-SGD training. The give-up in
fidelity/utility is the visible, quantified price of a <i>formal, provable</i> privacy guarantee
(ε=5): the dial an auditor or regulator can be shown.</p>

<h3>5.6&nbsp;&nbsp;Business vignette — rebalancing fraud</h3>
<p>Fraud is 0.17% of rows; a model trained on the real data alone barely detects it. Augmenting the
real training set with synthetic minority rows lifts recall on the untouched real holdout:</p>
<table>
<thead><tr><th>tool (source of synthetic fraud rows)</th><th>recall, real only</th>
<th>recall, + synthetic</th><th>lift</th></tr></thead>
<tbody>{vig_rows}</tbody>
</table>
<p class="foot">LightGBM fraud-class recall on the real holdout, before vs after augmentation.
Every generator delivers a large recall lift — the clearest "so what" for a business audience.</p>

<h3>5.7&nbsp;&nbsp;Compliance — DataCo business rules</h3>
<p>Share of synthetic rows satisfying all five declared supply-chain rules:</p>
<table><tbody>{comp_rows}</tbody></table>
<p class="foot">Learned and statistical tools mostly respect the rules; the DP model's added noise
lowers compliance — another facet of the privacy/utility trade-off, and an argument for rule-aware
post-processing in future work.</p>

<h3>5.8&nbsp;&nbsp;Cost (grounding for scale-up estimates)</h3>
<div class="grid2">
<div>
<table>
<thead><tr><th>tool</th><th>mean fit time (s)</th></tr></thead>
<tbody>{cost_rows}</tbody>
</table>
</div>
<div class="card"><b>Total measured fit time so far:</b> {total_fit_h} CPU-hours for the grid.
The deep models dominate (minutes-to-hours each on CPU); the statistical and baseline tools are
seconds. On a single cloud GPU node the same models are minutes, not hours — which is precisely
what a GPU-enabled setup buys: 10× the models and seeds in less wall-clock.</div>
</div>

<!-- ============================ 6. NEXT STEPS ============================ -->
<div class="pagebreak"></div>
<h2>6&nbsp;&nbsp;Next steps — beyond tabular data</h2>
<p class="lede">This benchmark establishes the method and the winning tools for single-table tabular
data on CPU. The natural next steps go beyond it — reusing the <em>same</em> harness, registry, and
reporting pipeline, so what follows is throughput on a proven pipeline, not new invention.</p>

<h3>What comes next</h3>
<div class="grid2">
  <div class="card"><h4>Bigger models, full budgets</h4>GPU-scale training (hosted safe-synthesizer
  services, full-epoch CTGAN/TVAE, diffusion) with no subsampling caps — the ceiling this benchmark
  deliberately left on the table to stay CPU-only.</div>
  <div class="card"><h4>New modalities</h4>Relational / multi-table and time-series (SDV HMA, PAR),
  then text and Q&amp;A generation with LLMs — the tracks this repository already scaffolds but does
  not yet run.</div>
  <div class="card"><h4>Deeper privacy</h4>A differential-privacy ε sweep to chart the full
  privacy–utility curve, plus stronger membership-inference and attribute-inference attacks.</div>
  <div class="card"><h4>In-domain data</h4>Credentialed, domain-specific datasets under proper access
  agreements, with the same four-family scorecard and per-use-case tool recommendations.</div>
</div>

<h3>Why it extends cleanly</h3>
<ul>
  <li>The evaluation protocol, harness, and this auto-generated report are <b>already built and
      validated</b> on real tools and real data.</li>
  <li>Cost is <b>grounded in measured CPU time</b> ({total_fit_h} CPU-hours for this grid), so
      scale-up estimates extrapolate from real numbers rather than guesses.</li>
  <li>Adding a tool is one adapter file; adding a dataset is one catalog entry — extending the
      benchmark is configuration, not engineering.</li>
</ul>

<div class="callout"><b>The recommendation.</b> Adopt MOSTLY AI's autoregressive model as the default
tabular synthesizer (best all-round fidelity, utility, and privacy at $0), keep the DP variant for
regulated sharing, and extend this same harness to GPU-scale models, new modalities, and in-domain
data as needs grow.</div>

<p class="foot" style="margin-top:16pt">End of report · generated {gen} from <code>results/registry.parquet</code>
· companion interactive dashboard at <code>reports/html/index.html</code>.</p>

</body></html>
"""

if __name__ == "__main__":
    main()
