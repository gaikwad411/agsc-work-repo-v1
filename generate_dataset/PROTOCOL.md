# AGSC Evaluation Protocol (frozen)

This document freezes every decision behind `results_master.csv` so the
paper can cite one documented protocol instead of mixing runs from
different dates/thresholds. `config.yaml` is the machine-readable form of
everything below — scripts read thresholds from it, nothing is hardcoded.

## 1. Dataset

- Path: `datasets/dataset_4/{cat_A,cat_B,cat_C,cat_D}.csv`
- SHA-256 (concatenation of the four files, sorted by filename):
  `7c9f828dba13eb3cd10992dcb62f18ebec9cdb0d89eb20fa864902f8914d1b89`
- 800 rows total, confirmed 200/category (A/B/C/D).
- Columns: `query_a, query_b, intent_equivalent (bool), category (str),
  cosine_similarity (float64), source (str)`. No nulls, no duplicate
  `(query_a, query_b)` pairs.
- Label encoding: `intent_equivalent` is `True` for every row in A and B,
  `False` for every row in C and D (confirmed by direct groupby — not
  assumed). Positive class ("hit") = 1 = A∪B; negative class ("miss") = 0 = C∪D.
- `cosine_similarity` is precomputed with OpenAI `text-embedding-3-small`
  at dataset-construction time (`construct_dataset_v2.py`); no live
  embedding calls are made by any script in this protocol.
- Every row's `source` = `gpt-4o-mini-generated` (GPT-4o-mini authored both
  the paraphrases and the adversarial pairs — see paper Limitations).
- Random seed = **42** everywhere a random draw occurs (split, bootstrap).

## 2. Metric definitions

- Positive class = **hit**.
- Overall (full/test/val set): Precision, Recall, F1 computed the standard
  way over the hit class (`common_eval.binary_metrics`).
- Per category: TP/FP/FN/TN + accuracy always reported.
  - Categories A, B, C are **single-class** by construction (A,B are 100%
    positive; C is 100% negative) — P/R/F1 are mathematically undefined
    there. We report **NaN**, not 0.0, and the reporting layer substitutes
    accuracy (or FP-rate for the negative-only case) instead of ever
    printing `F1=0.00` for a single-class slice. This was the exact bug in
    the previous `chart_nli_per_cat.png` (Phase 6 fixes it).
  - Category D is **also single-class** (100% negative — adversarial
    pairs are all label 0). Its headline metric is therefore **FP-rate**
    (fraction of the 200 adversarial pairs wrongly accepted as hits), not F1.
  - Category A's headline metric is **recall** (fraction of true
    paraphrases correctly recovered as hits) — this is the paraphrase
    false-miss story from the original draft.
  - The only slice where P/R/F1 are well-defined is the **overall**
    (all-category) set, because that's the only place both classes appear.

## 3. Sweep grids (the comparability fix)

Previously the GPTCache baseline was evaluated at a single fixed
`tau=0.7` while AGSC was swept over `alpha` — not a fair comparison. Every
method below is now swept, so each method produces a **curve**, not a point.

| Method | Swept parameters | Grid |
|---|---|---|
| GPTCache baseline | `tau` | `0.50, 0.51, …, 0.95` (46 points, step 0.01) |
| AGSC-YAKE | `alpha × tau_h × tau_a` | `alpha ∈ {0.0,…,1.0}` (11, step 0.1) × `tau_h ∈ {0.40,…,0.70}` (7, step 0.05) × `tau_a ∈ {0.0, 0.20}` → 154 configs |
| AGSC-KeyBERT | `alpha × tau_h × tau_a` | same grid, `tau_a ∈ {0.0, 0.40}` → 154 configs |

Decision rule (unchanged from `evaluate_agsc_v4.agsc_decision`, reused not
reimplemented): reject at Stage 1 if `overlap < tau_a`; else Stage 2 hit
iff `combined = alpha*overlap + (1-alpha)*cosine >= tau_h`.

### How the non-zero `tau_a` values were picked

Anchor overlap was computed once per pair per extractor
(`build_anchor_cache.py`, reusing `get_anchors` /
`compute_anchor_similarity` from `evaluate_agsc_v4.py`) and cached to
`anchor_cache.csv`, so the grid sweep is arithmetic on cached
`(cosine, overlap)` pairs rather than 154 re-extractions. The empirical
per-category overlap distributions drove the pre-filter choice:

- **YAKE** (Jaccard overlap, discrete-valued: pairs cluster at exactly
  0, 0.2, 0.5, 1.0 because top-3 keyword sets under Jaccard produce a
  small number of achievable ratios): Category C overlap is **exactly 0
  for all 200 pairs** (min=max=0), so *any* `tau_a > 0` already perfectly
  separates unrelated pairs — the choice of magnitude only matters for
  A/B/D. `tau_a = 0.20` is the smallest non-zero value that occurs
  frequently in the data (175/800 pairs land exactly on 0.2). At
  `tau_a=0.20` the Stage-1 gate retains only **3.5%** of Category A (its
  75th percentile overlap is 0 — YAKE anchors almost never share tokens
  across a true paraphrase), 91.0% of B, 0% of C, 83.5% of D. This is
  reported as a genuine (negative) finding: a lexical pre-filter is
  incompatible with recovering paraphrase recall, not tuned away.
- **KeyBERT** (embedding-based overlap, continuous-valued): Category C's
  maximum overlap across all 200 pairs is 0.3926. `tau_a = 0.40` is set
  marginally above that empirical maximum, so the gate perfectly
  separates unrelated pairs (0% pass) by construction, while retaining
  82.5% of A, 100% of B, and — importantly — **98.5% of D**. That last
  number is the quantitative version of the paper's Cat-D story: KeyBERT
  anchor overlap for adversarial pairs (mean 0.824) is statistically
  close to near-identical pairs (mean 0.914), so no single overlap
  threshold can separate D from B. This is *why* Phase 5's Pareto/floor
  analysis exists instead of just tuning `tau_a` harder.

## 4. Reference points (NOT swept — single frozen operating points)

Per the task brief, NLI and the local LLM are reference points in the
positioning story, not competitors in the swept-frontier comparison. Each
is run/derived **once** under one frozen rule, stated here, and never
reported under a second rule in the main tables.

- **NLI**: `cross-encoder/nli-deberta-v3-small`. Decision rule frozen to
  **strict** (hit iff `argmax(prob_contradiction, prob_entailment,
  prob_neutral) == entailment`) — the standard NLI reading of "same
  intent", rather than the looser neutral-inclusive rule used in one
  prior ad hoc run. Predictions are **reused from the existing
  `scores_nli_deberta-s.csv`** (verified to cover all 800 dataset_4 pairs
  exactly, via `(query_a, query_b, category)` join) by recomputing the
  strict-rule argmax from its stored `prob_entailment` /
  `prob_contradiction` / `prob_neutral` columns — no live model
  re-inference was performed, since the raw per-class probabilities were
  already cached from the prior run and are threshold-rule-agnostic.
- **Local LLM**: `gemma2:2b` via Ollama, frozen zero-shot prompt (`PROMPT_RICH`
  in `evaluate_llm.py`), temperature 0.1, `num_predict=3`. Predictions are
  **reused from `scores_llm_gemma2_2b.csv`** (verified to cover all 800
  pairs exactly). Re-running live would take ~2.5 hours at the previously
  measured 11.5s/pair and is not repeated here, per the "run once and
  cache" guardrail.

## 5. Split rule

`common_eval.stratified_split(df, seed=42, val_frac=0.4)`: for each
category independently, shuffle with `numpy.random.RandomState(42)` and
take the first 40% as **validation** (used only for threshold selection,
Phase 3), the remaining 60% as **test** (used only for reporting). No
training occurs anywhere in this protocol (nothing is fit besides
threshold selection by grid search on val). Result: 320 val pairs (80/cat),
480 test pairs (120/cat). Full-800 (in-sample) numbers are also kept
throughout, clearly labeled, for continuity with prior tables.

## 6. Tuning objectives (Phase 3)

Two tuned operating points are selected per swept method, both chosen on
**val only** and reported on **test**:

1. `max_f1` — the grid point maximizing overall F1 on val.
2. `min_cat_d_fp_rate` subject to `recall >= 0.80` on val — the grid point
   minimizing Category-D FP-rate among configs that clear an 0.80 overall
   recall floor. The 0.80 floor is a frozen, documented choice (not
   tuned): a cache that recovers fewer than 80% of true hits is not a
   useful production baseline regardless of how adversarially robust it is.

## 7. Statistics (Phase 4)

- Paired bootstrap, `n=1000`, `seed=42` (`common_eval.paired_bootstrap`):
  95% CIs via the 2.5/97.5 percentiles of the bootstrap distribution, on
  the *same* resampled indices for both methods being compared (paired,
  not independent, resampling).
- McNemar's exact test (`common_eval.mcnemar_test`, `scipy.stats.binomtest`)
  on Category-D predictions, comparing methods pairwise on the same items.

## 8. What this protocol deliberately does NOT change

- The underlying anchor-extraction and overlap logic (`get_anchors`,
  `compute_anchor_similarity`, `agsc_decision`, `gptcache_decision` in
  `evaluate_agsc_v4.py`) is imported and reused as-is. It was cleanly
  importable (verified: `import evaluate_agsc_v4` succeeds and exposes all
  four functions), so no shared-module refactor was needed.
- The dataset itself is not regenerated or rebalanced.
