# Evaluation protocol (tabular track)

Rationale for each choice in the synthetic-data-generation (SDG) evaluation protocol.

## The triangle
Every synthetic dataset sits somewhere in the fidelity–utility–privacy trade-space.
We report all three axes per synthesizer and never collapse them into one score.

```
            FIDELITY (statistical similarity)
               ▲
              ╱ ╲        A copy of the training data maximizes fidelity+utility
             ╱   ╲       and destroys privacy. Independent marginals maximize
            ╱  ★  ╲      privacy and destroy fidelity. Real systems pick ★.
           ╱       ╲
   PRIVACY ─────────▶ UTILITY (downstream task performance)
```

## Protocol invariants
1. **Holdout discipline.** 20% stratified holdout is created once at ingest and never
   shown to any synthesizer. It anchors (a) the TRTR ceiling, (b) TSTR test sets,
   (c) Anonymeter control attacks, (d) the DCR holdout baseline.
2. **Same sample size.** Every synthesizer emits `len(train)` rows unless configured otherwise.
3. **Two fidelity report families** (SDMetrics, mostlyai-qa) — no vendor grades its own homework alone.
4. **Baselines are mandatory.** `independent_baseline` (fidelity floor) and `smote_baseline`
   (utility bar) run in every experiment. A deep model that can't beat SMOTE on TSTR
   is not earning its compute.
5. **Rule-based generators** (dbldatagen, NeMo DD from-scratch) skip fidelity-vs-real —
   it is N/A by design, not a failure.

## Metric definitions
| Axis | Metric | Definition | Read |
|---|---|---|---|
| Fidelity | SDMetrics Column Shapes | mean 1−KS (num) / 1−TVD (cat) per column | >0.90 good |
| Fidelity | SDMetrics Pair Trends | correlation/contingency similarity across column pairs | >0.85 good |
| Fidelity | mostlyai-qa accuracy | 100−TVD on uni/bi-variate binned distributions | compare to holdout ceiling in report |
| Utility | TSTR retention | metric(train-on-syn, test-on-real) / metric(train-on-real, test-on-real) | >0.95 excellent, >0.90 usable |
| Privacy | Anonymeter risks | attacker advantage vs control attack ∈ [0,1] | <0.1 generally acceptable |
| Privacy | DCR/NNDR vs holdout baseline | descriptive only — flagged in every report | syn ≪ holdout ⇒ memorization red flag |
| Cost | fit_s / sample_s / peak_mem | wall-clock + RSS | fidelity-per-compute drives enterprise choice |

## Known limitations / TODO
- Anonymeter inference attack uses a fixed secret column; rotate secrets for robustness.
- No membership-inference (DOMIAS-style) attack yet — candidate contribution.
- Single seed; add 3-seed variance once runtimes are known.
- Multi-table track (SDV HMA vs MOSTLY AI context FKs) not yet designed — DataCo is
  denormalized; candidate creative contribution: re-normalize into orders/customers/products
  star schema and benchmark relational synthesis (SyntheRela-style).
