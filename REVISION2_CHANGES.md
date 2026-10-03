# REVISION 2 — change summary (2026-07-30)

Reframing, cleanup, and figure-correction round. No new experiments, no
threshold re-runs; every number is unchanged from the unified-protocol run
documented in `CHANGES.md`. Format remains IEEE two-column.

---

## Task 1 — De-risked the headline finding

The Cat-A/Cat-D cosine non-overlap is now presented as a **property of this
benchmark, by construction**, everywhere it appears:

- **§VII-A** retitled to "…is a degenerate step function, **by construction**",
  and a dedicated bolded *"Construction caveat, stated here rather than
  deferred"* passage now sits immediately after the finding is introduced —
  naming the Category-A ("no shared keywords") and Category-D ("similar
  words/structure") generation prompts as the likely direct cause, noting that
  cosine is heavily surface-driven, and calling out the 0.0007 margin across
  exactly 400 pairs as evidence of how constructed the separation is.
- **Introduction** now carries the same caveat at first mention, and
  explicitly disclaims the universal reading ("not a claim that cosine
  similarity is universally incapable of separating paraphrase from
  adversarial intent").
- **Language softened throughout.** Removed: "mathematically inseparable by
  cosine alone", "This is not a threshold-tuning problem; no threshold exists
  that solves it". Replaced with benchmark-scoped phrasing ("on this
  constructed benchmark, no threshold in our swept grid resolves the
  tension", "…on this dataset"). The Discussion and Conclusion were likewise
  rescoped.
- **Contribution #2 rewritten** — no longer claims "the mechanistic root cause
  of the whole precision/robustness tension"; now scoped to "on this
  constructed benchmark", names the generation prompts as likely cause, and
  points at the replication needed before it is read as a general property.
- **Replication promoted.** The human-authored / differently-generated
  replication moved from Future Work item #3 to item **#1**, described as "the
  single highest-priority follow-up", and is additionally named in §VII-A, the
  Introduction, and Contribution #2.
- **Table I caption** now states that the A and D generation instructions push
  surface-form similarity in opposite directions, tying the dataset design
  directly to the §VII-A result.

## Task 2 — All notebook/artifact filenames removed from the paper body

Every one of the following was removed from body prose and captions:
`PROTOCOL.md`, `config.yaml`, `CHANGES.md`, `pareto_points.csv`,
`stats_bootstrap.csv`, `tuned_operating_points.csv`, `error_overlap_catD.csv`,
`stats_mcnemar.txt`, `evaluate_agsc_v4.py`, `construct_dataset_v2.py`,
`measure_latency.py`, `evaluate_llm.py`, `agsc_decision`, `get_anchors`,
`compute_anchor_similarity`, and the internal dataset name `dataset_4`.

Each was replaced with the normal scholarly reference it stood in for — a
Table number, a Section number, or a plain description. Examples: "the
two-stage decision rule (Algorithm 1)" replaces "`agsc_decision` in
`evaluate_agsc_v4.py`"; "a machine-readable configuration rather than
hardcoded" replaces "`PROTOCOL.md` and `config.yaml`".

One reproducibility sentence added to **§VI Experimental Protocol** pointing to
an accompanying code and data repository, which now carries all the
reproducibility weight. Function/variable names remain inside the Algorithm 1
pseudocode block only (normal practice). Verified programmatically: **zero
occurrences** of any of the above strings in body paragraphs or captions.

## Task 3 — FIGURE AUDIT (full results)

Every figure was re-derived from `results_master.csv` / `pareto_points.csv`
and cross-checked against the table it corresponds to.

### ⚠ The reported Fig. 2 defect was partly misdiagnosed — reporting rather than silently "fixing"

The brief stated Fig. 2 "plots only four series — the GPTCache baseline is
missing". **The baseline was not dropped, and there is no bug in the plotting
code.** Verified directly: the old figure's method list included `gptcache`,
its config lookup (`tau0.7`) returned all four category rows, and no value was
NaN. What actually happened is a *visual* ambiguity, not a data loss:

| method | Cat A | Cat B | Cat C | Cat D |
|---|---|---|---|---|
| GPTCache | **0.000** | 0.995 | 1.000 | 0.155 |
| AGSC-YAKE | **0.000** | 0.825 | 1.000 | 0.430 |
| AGSC-KeyBERT | 0.730 | 1.000 | 1.000 | 0.005 |
| NLI | 0.830 | 0.980 | 1.000 | 0.610 |
| Local LLM | 0.980 | 1.000 | 1.000 | 0.405 |

In Category A, GPTCache **and** AGSC-YAKE both have genuinely zero accuracy,
so both rendered as zero-height (invisible) bars. GPTCache's bars *were*
present and visible in Categories B, C and D. With five narrow bars per group
and 90°-rotated value labels, reading this as "the baseline series is missing"
is understandable — but the underlying claim of a dropped series is not
supported by the data, so no code bug was "fixed".

**The second reported defect is fully confirmed:** Categories B and C carry
essentially no signal (every method 0.825–1.000, four of five methods ≥0.98 in
B and all five at 1.000 in C), consuming half the figure and flattening the
visual scale toward 1.0.

**Action taken (as instructed):** Fig. 2 replaced with a single scatter plot of
Cat-A recall (x) vs. Cat-D FP-rate (y), one labelled point per method at
default configuration, stars for the two reference points, sized for
two-column width (3.4 in). Categories B and C are omitted, with one line in
the caption stating they are trivial sanity checks all methods pass at ≈1.0.
This also removes the zero-height-bar ambiguity entirely: GPTCache and
AGSC-YAKE now appear as two clearly distinct labelled points that happen to
share x=0, differing visibly in y (0.845 vs. 0.570) — a point the surrounding
prose now makes explicitly.

### Audit of the remaining figures — all correct, no numerical mismatches

| Figure | Promised series | Present? | Values match table? |
|---|---|---|---|
| **Fig. 1** (pipeline diagram) | n/a — schematic, no plotted data | n/a | n/a (checked: labels match Algorithm 1) |
| **Fig. 3** (Pareto frontier) | all 5 methods in cloud + highlighted frontier | ✅ all 5 present | ✅ all 5 frontier points match Table II exactly (0.000/0.00, 0.000/0.00, 0.390/0.83, 0.595/0.98, 1.000/0.99); frontier size 5 = 5 |
| **Fig. 4** (P–R envelopes) | 3 swept envelopes + 2 reference stars | ✅ 46 / 154 / 154 configs + 1 + 1 | ✅ consistent with Table III |
| **Fig. 5** (cost vs. F1) | 5 method points | ✅ all 5 present | ✅ matches full-800 default F1 (0.518 / 0.486 / 0.732 / 0.862 / 0.866) |

**One consistency nuance found and fixed by labelling (not a mismatch):**
Figs. 4 and 5 plot **full-800 default-config** values, whereas Tables III–IV
report **held-out test-split** values, so e.g. NLI's F1 reads 0.862 in Fig. 5
but 0.853 in Table IV. Both are correct for their respective splits. Rather
than change either number, both figure titles now state the split explicitly
so the two cannot be misread as contradicting.

All four data figures regenerated at 300 dpi.

## Task 4 — Sharpened contribution framing

- **New bolded Discussion passage:** *"No interior AGSC configuration is
  Pareto-optimal on this benchmark."* States plainly that of 356
  configurations the non-dominated set contains only the two trivial baseline
  corners, the two reference points, and one AGSC-KeyBERT extreme at
  FP-rate=1.0; that every *useful* interior AGSC point is dominated, and
  dominated specifically by NLI; and gives the honest reading — "AGSC buys a
  dial where the baseline had only a switch, and that dial is worth having,
  but every setting of it is beaten by a different method." Table II's caption
  now says the same.
- **Cascade / error-overlap elevated to the paper's primary positive
  contribution:** it is now the closing clause of the abstract ("The strongest
  positive result is diagnostic…"), a listed contribution, the subject of an
  expanded Discussion paragraph, and — changed from the previous draft — the
  **opening paragraph of the Conclusion** rather than one of five future-work
  bullets.

## Task 5 — Minor cleanups

- **Abstract cut from ~250 to 172 words.** Retained only the numbers that
  carry the story: the 0.6499/0.6506 non-overlap, and the McNemar
  p=1.2×10⁻¹⁹ with the 69-of-120 gap. Removed the grid sizes (46/154/154),
  the "F1-maximization is dangerous" detail, and the 49ms-vs-<1ms latency
  figures — all of which remain in the body.
- **Contribution #5 removed** (the self-referential "we fixed a copy-paste bug
  in our own earlier draft"), along with the `CHANGES.md` pointer. The
  corrected recall values stand silently in the tables.
- **Table III footnote added,** and made more precise than requested after
  verification: the two AGSC rows are *byte-identical* because both
  extractors' F1-optimal configurations collapse to α=0 (pure cosine at
  τh=0.4), making them literally the same classifier; the GPTCache row is
  close but genuinely **distinct**, since its own F1-optimal threshold is
  τ=0.5, differing on **18 of 480** test pairs. (The brief's phrasing implied
  all three coincide; they do not, and the footnote now says so accurately.)

## ⚠ Page count vs. PCEMS CFP — needs a decision

**Current length: 9 pages** (IEEE two-column, US Letter, 0.75in margins).

PCEMS 2026 is the 5th International Conference on Paradigm Shifts in
Communication, Embedded Systems, Machine Learning and Signal Processing (VNIT
Nagpur, 30–31 Oct 2026). Its 2026 submission-guidelines page could not be
retrieved (TLS certificate error on the conference host), but the **PCEMS 2023
CFP specifies a maximum of six (6) printed A4 pages**, two-column IEEE
template. If that limit carries over, **the paper is 3 pages over** and cannot
be submitted as-is.

This was not resolved unilaterally, because cutting a third of the paper is an
editorial decision about which results to sacrifice, not a formatting tweak.
Options, cheapest first:

1. **Figure/table consolidation only (~1–1.5 pages).** Fig. 1 (pipeline
   diagram) and Algorithm 1 are largely redundant — one could go. Fig. 4 (P–R
   envelopes) overlaps conceptually with Fig. 3 (Pareto). Tables IV and V
   could merge into one statistics table.
2. **Cut a results subsection (~1 page).** §VII-F (latency/cost) is the least
   load-bearing for the paper's argument; Table VI's latency numbers could be
   reduced to two sentences in the Discussion.
3. **Trim Limitations from six bullets to three** and tighten Related Work
   (~0.5 page).
4. **Target a different venue** whose limit fits 8–9 pages.

Also worth confirming: the current geometry is **US Letter**, while the PCEMS
CFP specifies **A4**. That should be switched before submission regardless of
the page-count decision.

---

## Files changed

- `research_paper/build_paper_v2.py` — all Task 1–5 text edits
- `research_paper/AGSC_Research_Paper.docx` — rebuilt
- `research_paper/AGSC_Research_Paper.pdf` — re-rendered, 9 pages, visually verified
- `generate_dataset/make_figures.py` — `fig_per_category_corrected()` replaced
  by `fig_default_tradeoff()`; split-labelling added to Fig. 4 and Fig. 5 titles
- `generate_dataset/figures/*.png` — all four data figures regenerated at 300 dpi
  (`chart_nli_per_cat.png` retains its filename but is now the scatter plot)
