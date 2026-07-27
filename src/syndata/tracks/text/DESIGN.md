# Text track — design (scaffold)

**Goal:** generate business-realistic unstructured text conditioned on tabular rows —
e.g., customer-service narratives, delivery-exception notes, product descriptions —
and evaluate quality without human labelers.

## Planned engines (adapters mirror the tabular pattern)

| Engine | Route | Needs |
|---|---|---|
| NeMo Data Designer LLM columns | seed dataset = DataCo rows; `text` column with Jinja prompt over row fields; validation columns (LLM-judge) in-loop | NVIDIA_API_KEY (build.nvidia.com free tier) or any OpenAI-compatible endpoint |
| Databricks `ai_query` | SQL/Spark batch over Delta table of rows | Databricks workspace |
| MOSTLY AI text columns | fine-tune HF CausalLM on (row -> text) pairs | GPU; requires REAL text to learn from — only viable once we have seed narratives |

## Evaluation plan
- LLM-as-judge rubric (groundedness in the conditioning row, fluency, diversity) — MLflow 3 judges or NeMo Evaluator.
- Distributional checks: length/vocabulary distributions, self-BLEU for mode collapse, dedup rate (MinHash).
- Leakage check: no verbatim PII from conditioning rows.

## Interface (to implement)
```python
class BaseTextGenerator(abc.ABC):
    def generate(self, seed_rows: pd.DataFrame, prompt_template: str) -> pd.Series: ...
```
Config lives in `configs/text_dataco.yaml` (to be written when credentials exist).
