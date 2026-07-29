# CHANGES — unified evaluation protocol (2026-07-29)

Summary of the work done to fix the comparability problem in the AGSC
evaluation (GPTCache baseline evaluated at a single fixed τ=0.7 while AGSC
was swept over α) and to rebuild the paper around the result. Full detail
of every frozen decision is in `generate_dataset/PROTOCOL.md`.

## What changed

- **One frozen protocol, not mixed runs.** Every method (GPTCache, AGSC-YAKE,
  AGSC-KeyBERT) is now swept on the identical 800 pairs, same seed (42):
  GPTCache over 46 τ values, each AGSC extractor over a 154-point
  α×τh×τa grid. NLI and the local LLM are explicit single frozen reference
  points, not additional swept competitors.
- **No anchor logic was reimplemented.** `get_anchors` and
  `compute_anchor_similarity` are imported directly from
  `evaluate_agsc_v4.py` (verified cleanly importable — no shared-module
  refactor was needed) and used to build a per-pair anchor-overlap cache
  once, so the grid sweep is arithmetic rather than 308 re-extractions.
- **NLI and LLM reference points were reused from cache, not re-run.**
  Both `scores_nli_deberta-s.csv` and `scores_llm_gemma2_2b.csv` were
  verified to cover all 800 `dataset_4` pairs exactly (join-checked on
  `query_a`/`query_b`/`category`) before reuse. NLI's frozen "strict"
  rule was recomputed from its cached per-class probabilities (no live
  model call); the LLM's cached zero-shot predictions were used directly
  rather than re-running ~2.5 hours of live Ollama inference.
- **New val/test split + tuning protocol.** Each swept method's
  thresholds are now chosen on a 320-pair validation fold and reported on
  a held-out 480-pair test fold, removing the "thresholds set by
  inspection" limitation from the original draft.
- **New statistics.** Paired-bootstrap 95% CIs (n=1000) and McNemar's
  exact test were added — neither existed before.
- **New files:** `PROTOCOL.md`, `config.yaml`, `env.txt`, `common_eval.py`,
  `build_anchor_cache.py`, `run_unified_sweep.py`,
  `tune_operating_points.py`, `run_statistics.py`, `pareto_analysis.py`,
  `make_figures.py` (all in `generate_dataset/`), plus their outputs
  (`anchor_cache.csv`, `results_master.csv`, `predictions/` — 356 files,
  `tuned_operating_points.csv`, `stats_bootstrap.csv`, `stats_mcnemar.txt`,
  `pareto_points.csv`, `embedding_only_floor.csv`, `error_overlap_catD.csv`,
  `figures/`).
- **Paper rewritten**: `research_paper/build_paper_v2.py` replaces
  `build_paper_ieee.py` (deleted, superseded) and produces the current
  `AGSC_Research_Paper.docx` / `.pdf`.

## Results that contradict prior claims — surfaced, not smoothed over

1. **The old paper's Table II recall values for GPTCache, AGSC-YAKE, and
   AGSC-KeyBERT were wrong.** Recomputing directly from `dataset_4`
   (same decision logic as `evaluate_agsc_v4.py`, cross-checked against
   the confusion counts already in the old Table III, which were
   correct) gives:

   | Method | Old draft (wrong) | Corrected |
   |---|---|---|
   | GPTCache, τ=0.7 | P=0.541 **R=0.518** F1=0.518 | P=0.541 **R=0.498** F1=0.518 |
   | AGSC-YAKE, default | P=0.591 **R=0.486** F1=0.486 | P=0.591 **R=0.413** F1=0.486 |
   | AGSC-KeyBERT, default | P=0.635 **R=0.732** F1=0.732 | P=0.635 **R=0.865** F1=0.732 |

   In all three cases the old "Recall" column silently held the *F1*
   value instead (a copy-paste bug in a hand-maintained reference table
   in `evaluate_llm.py`/`evaluate_nli.py`, not in the underlying
   per-pair data). Precision and F1 were already correct; only Recall
   was wrong, and only in that one hardcoded table. This has no effect
   on the earlier per-category confusion tables (Table III of the old
   draft), which were always computed correctly from real output files.

2. **Category A and Category D cosine similarities are completely
   non-overlapping** (Cat A: 0.3706–0.6499; Cat D: 0.6506–0.9396, zero
   pairs crossing in either direction). This was not claimed or known
   before. It means the GPTCache baseline's own (recall, FP-rate) curve
   is a hard step function, not a gradual trade-off — no τ exists that
   buys nonzero paraphrase recall without accepting literally 100% of
   adversarial pairs. This is the strongest single finding of the
   analysis and is now the paper's headline result.

3. **The KeyBERT-vs-YAKE "trade-off" is sharper than previously framed.**
   The original draft said "YAKE trades recall for robustness, KeyBERT
   trades robustness for recall" — true, but incomplete. Under the val/test
   grid search, *every* AGSC-YAKE configuration on the validation fold
   that clears a 0.80 recall floor has Category-D FP-rate exactly 1.0;
   the moment the threshold tightens enough to reduce FP-rate at all,
   recall collapses to ≈0.07. There is no smooth middle ground for YAKE
   within the swept grid — closer to an on/off switch than a dial. Once
   tuned to a usable recall, YAKE and KeyBERT's tuned configurations
   converge to *identical* predictions (both degenerate to α=0, i.e.
   pure cosine) with identically poor Category-D behavior.

4. **NLI significantly beats AGSC-KeyBERT's best achievable
   adversarial-robustness configuration** (McNemar's exact test on
   Category-D test pairs, p=1.2×10⁻¹⁹) — not previously statistically
   tested. Of the 118 Category-D test pairs either method gets wrong, 69
   (58%) are wrong for KeyBERT alone vs. 1 (1%) for NLI alone, meaning
   NLI resolves a large, specific class of adversarial pairs that
   anchor-overlap scoring structurally cannot.

## Known follow-ups (see paper Limitations, Section IX)

- Whether the Cat-A/Cat-D cosine separation is a genuine embedding-space
  property or an artifact of GPT-4o-mini's specific generation prompts
  is untested — flagged explicitly as the top validation priority.
- The cascade architecture motivated by finding #4 is proposed in the
  paper's Discussion but not implemented or benchmarked here.
- NLI/LLM remain single frozen reference points (no grid search applied
  to them), by design — do not read their Table II–IV position as "best
  achievable" for either method class.
