# Benchmark Datasets Catalog

**Purpose:** Curated public datasets for the comparative SDG evaluation, organized by modality × domain.
**Selection criteria:** publicly licensed, widely cited (comparable to prior art), CPU-tractable where possible, and spanning four target domains (cross-industry, finance/insurance, healthcare/clinical, retail-CPG-supply-chain).

**Access legend:** 🟢 open download · 🔵 free account (Kaggle/HF) · 🔴 credentialed (DUA + training)
**Size legend:** S ≤ 50k rows · M 50k–500k · L 500k–5M · XL > 5M

---

## How this maps to the evaluation

Each dataset is tagged with the **track(s)** it feeds and the **tools** it stress-tests. The four tracks mirror the modality scope of the evaluation:

| Track | Primary tools exercised | Headline metric families |
|---|---|---|
| T1 Tabular (single-table) | SDV, MOSTLY AI, NeMo Safe Synthesizer, synthcity, YData | fidelity · utility (TSTR) · privacy (DCR/MIA/DP) |
| T2 Relational & time-series | SDV HMA/PAR, MOSTLY AI, SyntheRela methods, K2view | FK integrity · cross-table fidelity · forecast utility |
| T3 Unstructured text | NeMo Data Designer, Databricks `ai_query`, distilabel, MOSTLY AI text | diversity · downstream utility · LLM-judge quality · PII leakage |
| T4 Q&A / SFT / eval | Databricks `generate_evals_df`, NeMo, DataDreamer | grounding · coverage · judge score · fine-tune lift |

---

## T1 — Tabular (single-table)

| Dataset | Domain | Size | Why it's here | Access | Link |
|---|---|---|---|:---:|---|
| DataCo Supply Chain | Retail/SCM | M (180k×53) | Wide mixed-type operational table; imbalanced late-delivery target for TSTR/rebalancing; carries declarable business rules for a compliance metric. | 🔵 | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) |
| UCI Adult / Census Income | Cross-industry | S (48k×15) | The canonical tabular-synth benchmark; every paper reports it → external comparability. | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/2/adult) |
| Default of Credit Card Clients | Finance | S (30k×24) | Credit-risk classification; standard for utility + fairness checks. | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| Bank Marketing | Finance | S (45k×17) | Mixed categorical/numeric; imbalanced target; conditioning tests. | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| Credit Card Fraud (ULB) | Finance | M (285k×31) | Extreme class imbalance (0.17%) → the reference case for minority-class rebalancing + privacy. | 🔵 | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Diabetes 130-US hospitals | Healthcare | M (101k×50) | Wide healthcare table, high-cardinality categoricals; open (no DUA). | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) |
| CMS DE-SynPUF | Healthcare | L | Medicare synthetic claims — a *reference synthetic* baseline to benchmark against. | 🟢 | [CMS](https://www.cms.gov/data-research/statistics-trends-reports/medicare-claims-synthetic-public-use-files) |
| Online Retail II | Retail/CPG | L (1M) | Transaction lines; feeds both tabular and time-series tracks. | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) |

## T2 — Relational (multi-table) & time-series

| Dataset | Domain | Structure | Why it's here | Access | Link |
|---|---|---|---|:---:|---|
| Berka / PKDD'99 | Finance | 8 tables | The canonical relational-finance benchmark for SDV/SyntheRela; loans + transaction histories. | 🟢 | [SyntheRela](https://github.com/martinjurkovic/syntherela) |
| Rossmann Store Sales | Retail | 2 tables + TS | Store metadata × daily sales; doubles as a forecasting/time-series case. | 🔵 | [Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data) |
| Olist Brazilian E-commerce | Retail/CPG | ~9 tables | Realistic FK-heavy schema (orders/items/payments/reviews) → referential-integrity stress test. | 🔵 | [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) |
| IMDB / MovieLens | Cross-industry | 7 tables | General-purpose relational with rich categoricals; used across relational-synth papers. | 🟢 | [MovieLens](https://grouplens.org/datasets/movielens/) |
| RelBench v2 | Cross-industry + clinical/ERP | 11 DBs, 22M rows | Modern Stanford relational benchmark (incl. a clinical DB) with predictive tasks → utility scoring for relational synth. | 🟢 | [relbench.stanford.edu](https://relbench.stanford.edu/) |
| M5 Forecasting (Walmart) | Retail/SCM | Hierarchical TS | Demand forecasting at scale; TSTR-forecast utility for sequential synth. | 🔵 | [Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy) |
| Individual Household Power | Cross-industry | Univariate TS | Long high-frequency series; PAR/temporal-autocorrelation tests. | 🟢 | [UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| PaySim (mobile money) | Finance | Event-sequence | Simulated transaction sequences with fraud labels; sequential + privacy. | 🔵 | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) |

> Note: `SyntheRela` and `sdv.datasets.demo(...)` package several of these with ready-made schemas/metadata — fastest path to a first relational run.

## T3 — Unstructured text

| Dataset | Domain | Size | Why it's here | Access | Link |
|---|---|---|---|:---:|---|
| Amazon Reviews 2023 (McAuley) | Retail/CPG | XL | Product reviews + descriptions; conditional text-from-tabular generation. | 🔵 | [HF](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) |
| Bitext Customer Support | Cross-industry | M | Intent-tagged support dialogues → customer-service narrative synthesis. | 🔵 | [HF](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) |
| Financial PhraseBank | Finance | S | Labeled financial sentences; downstream-classifier utility for synth text. | 🔵 | [HF](https://huggingface.co/datasets/financial_phrasebank) |
| SEC EDGAR 10-K filings | Finance | XL | Public long-form corpus; source docs for both text synth and T4 Q&A grounding. | 🟢 | [SEC](https://www.sec.gov/edgar/search/) |
| MTSamples medical transcriptions | Healthcare | S | De-identified clinical note samples — open alternative to MIMIC for a first pass. | 🟢 | [mtsamples.com](https://mtsamples.com/) |
| MIMIC-IV-Note | Healthcare | L | Real de-identified discharge notes; gold standard but **credentialed**. | 🔴 | [PhysioNet](https://physionet.org/content/mimic-iv-note/) |

## T4 — Q&A / SFT / evaluation sets

| Dataset | Domain | Type | Why it's here | Access | Link |
|---|---|---|---|:---:|---|
| SQuAD 2.0 | Cross-industry | Extractive QA | Baseline reference for grounding/answerability metrics. | 🟢 | [rajpurkar.github.io](https://rajpurkar.github.io/SQuAD-explorer/) |
| HotpotQA | Cross-industry | Multi-hop QA | Tests coverage/complexity of synthesized questions. | 🟢 | [hotpotqa.github.io](https://hotpotqa.github.io/) |
| FinQA / ConvFinQA | Finance | Numeric doc QA | Doc-grounded financial reasoning; compares against generated Q&A over 10-Ks. | 🟢 | [FinQA](https://github.com/czyssrs/FinQA) · [ConvFinQA](https://github.com/czyssrs/ConvFinQA) |
| TAT-QA / TAT-DQA | Finance | Table+text QA | Hybrid table-and-text reasoning benchmark. | 🟢 | [TAT-QA](https://nextplusplus.github.io/TAT-QA/) |
| PubMedQA | Healthcare | Biomedical QA | Reference set for grounding/faithfulness in clinical QA synthesis. | 🟢 | [pubmedqa.github.io](https://pubmedqa.github.io/) |
| MedMCQA | Healthcare | Medical MCQ | Coverage/difficulty distribution reference. | 🟢 | [HF](https://huggingface.co/datasets/openlifescienceai/medmcqa) |
| WixQA / MTRAG | Enterprise | RAG eval | Enterprise-RAG references for `generate_evals_df` comparison. | 🟢 | [WixQA](https://arxiv.org/abs/2505.08643) |

---

## Access & licensing notes (read before download)

- **Credentialed (🔴) data** (MIMIC-IV family) requires a PhysioNet account, CITI "Data or Specimens Only Research" training, and a signed Health Data Use Agreement. Budget ~1–2 weeks lead time. For the *initial* wide-audience report, prefer the open healthcare substitutes (Diabetes 130, CMS DE-SynPUF, MTSamples) and add MIMIC in a later specialized pass.
- **Kaggle/HF (🔵)** need a free account + API token; competition datasets (Rossmann, M5) require accepting rules.
- **Licenses vary** — record each dataset's license in `catalog.yaml` at download time. UCI is generally CC BY 4.0; SEC EDGAR is public domain; Kaggle datasets vary (check per-dataset). This matters for any downstream redistribution of synthesized data.
- **Immutability:** raw downloads land in `data/raw/<track>/<dataset>/` and are never edited. Cleaning/splitting writes to `data/interim/` and `data/splits/`. Every split is recorded in a `manifest.json`.

## Recommended starter set (first full pass, CPU-only)

To get a defensible cross-tool comparison quickly without GPU or credentialed data:

1. **T1:** Adult, Credit Card Fraud, Diabetes 130, DataCo — covers cross-industry, finance, healthcare, retail.
2. **T2:** Berka (relational finance) + Rossmann (relational + time-series retail) via SyntheRela/SDV demos.
3. **T3:** Bitext support + Financial PhraseBank (small, downstream-classifier utility works on CPU).
4. **T4:** FinQA + PubMedQA as references; generate Q&A over a small SEC 10-K / guideline corpus.

Everything above is downloadable without GPU; the deep/text-generation tools that *need* GPU are deferred to a GPU-enabled phase.
