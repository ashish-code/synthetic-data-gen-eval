# Q&A track — design (scaffold)

**Goal:** synthesize Q&A / eval-set pairs grounded in a business document corpus
(SOPs, product sheets, supply-chain policy docs) for RAG/agent evaluation and SFT.

## Planned engines

| Engine | Route | Needs |
|---|---|---|
| Databricks `generate_evals_df` | docs -> (request, expected_facts, guidelines) eval sets; scores via MLflow 3 judges | Databricks workspace (databricks-agents SDK) |
| NeMo Data Designer + Curator | persona/topic samplers -> LLM Q gen -> LLM A gen -> LLM-judge validation column -> Curator dedup (MinHash) | LLM endpoint |
| DIY pipeline (fallback) | chunk docs -> question gen prompt -> answer gen w/ citation -> judge filter | any OpenAI-compatible endpoint |

## Quality control (non-negotiable, from methods doc §6)
1. **Verification beats volume** — judge-filter or execution-check every pair; discard < threshold.
2. **Dedup** (exact + MinHash + semantic) before any training/eval use.
3. **Grounding audit**: every answer must be attributable to a source chunk (no parametric hallucination in "grounded" sets).
4. **Difficulty stratification**: tag pairs easy/medium/hard (judge-rated) so eval sets don't saturate.

## Interface (to implement)
```python
class BaseQAGenerator(abc.ABC):
    def generate(self, corpus_dir: Path, n_pairs: int) -> pd.DataFrame:  # [question, answer, source_uri, difficulty]
        ...
```
First corpus candidate: synthesize SOP-style docs FROM DataCo aggregates (self-bootstrapping demo), since no real doc corpus is available yet.
