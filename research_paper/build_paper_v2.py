"""
Builds AGSC_Research_Paper.docx (v2) — rewritten around the unified
evaluation protocol (see ../generate_dataset/PROTOCOL.md). IEEE-conference-
like two-column layout, same helper infrastructure as build_paper_ieee.py.
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x55, 0x55, 0x55)
BLACK = RGBColor(0x00, 0x00, 0x00)
FONT = "Times New Roman"

FIGS = "../generate_dataset/figures"

doc = Document()
normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(10)

PAGE_W, PAGE_H = Inches(8.5), Inches(11)
MARGIN = Inches(0.75)
_section_started = False


def set_columns(section, num, space_in=0.22):
    sectPr = section._sectPr
    for el in sectPr.findall(qn("w:cols")):
        sectPr.remove(el)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num))
    if num > 1:
        cols.set(qn("w:space"), str(int(space_in * 1440)))
    sectPr.append(cols)


def switch_section(cols):
    global _section_started
    if not _section_started:
        sec = doc.sections[0]
        _section_started = True
    else:
        sec = doc.add_section(WD_SECTION.CONTINUOUS)
    sec.page_width, sec.page_height = PAGE_W, PAGE_H
    sec.left_margin = sec.right_margin = MARGIN
    sec.top_margin = sec.bottom_margin = MARGIN
    set_columns(sec, cols)
    return sec


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
_h1_idx = [-1]
_h2_idx = [0]


def para(text, *, italic=False, bold=False, size=9.5, align="justify", space_after=6,
         color=None, line_spacing=1.08):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    r = p.add_run(text)
    r.italic = italic
    r.bold = bold
    r.font.name = FONT
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def mixed(parts, align="justify", space_after=6, size=9.5):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.08
    for text, kw in parts:
        r = p.add_run(text)
        r.bold = kw.get("bold", False)
        r.italic = kw.get("italic", False)
        r.font.name = FONT
        r.font.size = Pt(kw.get("size", size))
    return p


def h1(title):
    _h1_idx[0] += 1
    _h2_idx[0] = 0
    numeral = ROMAN[_h1_idx[0]]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(f"{numeral}. {title.upper()}")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(11)
    r.font.color.rgb = BLACK


def h1_unnumbered(title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(title.upper())
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(11)


def h2(title):
    letter = chr(ord("A") + _h2_idx[0])
    _h2_idx[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{letter}. {title}")
    r.italic = True
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(10)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.08
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(9.5)


def caption(text, prefix_bold=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(10)
    if prefix_bold:
        r = p.add_run(prefix_bold)
        r.bold = True
        r.font.name = FONT
        r.font.size = Pt(8.5)
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    return p


def shade_cell(cell, hexcolor):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(shd)


def make_table(headers, rows, widths, first_col_left=True, fontsize=8.0):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.autofit = False
    hdr = t.rows[0].cells
    for i, htext in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(htext)
        r.bold = True
        r.font.name = FONT
        r.font.size = Pt(fontsize)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade_cell(hdr[i], "1F4E79")
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.name = FONT
            r.font.size = Pt(fontsize)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ri % 2 == 1:
                shade_cell(cells[i], "F2F6FA")
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
    return t


def figure(path, width_in, caption_text, fig_no):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(path, width=Inches(width_in))
    caption(caption_text, prefix_bold=f"Fig. {fig_no}. ")


def code_box(lines):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.autofit = False
    cell = t.rows[0].cells[0]
    cell.width = Inches(7.0)
    shade_cell(cell, "F5F5F5")
    cell.text = ""
    for i, line in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(8.3)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 (single column) — Title block
# ══════════════════════════════════════════════════════════════════════════
switch_section(1)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.paragraph_format.space_after = Pt(6)
r = p.add_run("AGSC: Anchor-Guided Semantic Caching")
r.bold = True
r.font.name = FONT
r.font.size = Pt(20)
r.font.color.rgb = BLACK

para("Mapping the Precision–Robustness Frontier for LLM Query-Cache Decision Rules",
     italic=True, size=12.5, align="center", space_after=10, color=RGBColor(0x33, 0x33, 0x33))

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(2)
r = p.add_run("AGSC Project")
r.font.name = FONT
r.font.size = Pt(11)
p2 = doc.add_paragraph()
p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p2.paragraph_format.space_after = Pt(14)
r2 = p2.add_run("Working Draft — July 2026 — evaluated under a single frozen protocol (PROTOCOL.md)")
r2.italic = True
r2.font.name = FONT
r2.font.size = Pt(9.5)
r2.font.color.rgb = GREY

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 (two columns)
# ══════════════════════════════════════════════════════════════════════════
switch_section(2)

mixed([("Abstract— ", {"bold": True, "italic": True}),
       ("Semantic caching reuses a cached LLM response when an incoming query is judged to "
        "share intent with a previously seen one. The standard approach thresholds embedding "
        "cosine similarity; we show, under one frozen evaluation protocol (identical dataset, "
        "seed, and decision rules for every method), that this signal is not merely imprecise "
        "but degenerate for our benchmark: on a category of true paraphrases (A) and a category "
        "of adversarial near-duplicates (D) drawn from the same domains, every Category-A cosine "
        "similarity (max 0.6499) is lower than every Category-D cosine similarity (min 0.6506) — "
        "zero overlap across 400 pairs. Consequently a cosine threshold is a step function: it "
        "either recovers zero paraphrase recall or accepts literally 100% of adversarial pairs as "
        "cache hits, with nothing achievable in between. We evaluate two anchor-guided extensions "
        "(AGSC, using lexical YAKE or semantic KeyBERT keyphrase overlap combined with cosine), "
        "a cross-encoder NLI classifier, and a local zero-shot LLM judge, sweeping every "
        "thresholded method across a documented grid (46 baseline points; 154 points each for "
        "AGSC-YAKE/KeyBERT) and reporting NLI/LLM as single frozen reference points. Anchor "
        "overlap is what makes intermediate operating points possible at all — not because it "
        "escapes some sophisticated frontier, but because it has a different-shaped distribution "
        "than cosine and breaks the step function. We map the resulting precision–robustness "
        "trade-off explicitly as a Pareto frontier over 356 configurations, validate it with "
        "paired-bootstrap 95% confidence intervals and McNemar's exact test, and show that naive "
        "F1 maximization is actively dangerous here: the F1-optimal configuration for every swept "
        "method lands at Category-D false-positive rate ≈1.0. NLI significantly outperforms the "
        "best achievable AGSC-KeyBERT adversarial-robustness operating point (McNemar "
        "p=1.2×10⁻¹⁹) but at 49ms/pair versus <1ms for the anchor pre-filter, motivating a cascade "
        "architecture rather than a single winner-take-all method.", {})], size=9)

mixed([("Index Terms— ", {"bold": True, "italic": True}),
       ("semantic caching, Pareto frontier, keyword extraction, keyphrase embeddings, natural "
        "language inference, cross-encoders, statistical validation, small language models",
        {"italic": True})], size=9)

# ── I. Introduction ─────────────────────────────────────────────────────
h1("Introduction")
para(
    "LLM-backed applications frequently receive queries that are semantically identical to "
    "ones seen before, differing only in surface wording. Semantic caching reduces redundant "
    "LLM calls by reusing a cached response when a new query is judged to share intent with a "
    "previously cached one. The standard implementation — exemplified by the open-source "
    "GPTCache project [1] — embeds each query and accepts a cache hit when cosine similarity "
    "exceeds a fixed threshold. A single global threshold cannot simultaneously accept "
    "paraphrases that are lexically distant but intent-equivalent, and reject adversarial "
    "near-duplicates that are lexically close but intent-different."
)
para(
    "This paper's central empirical result sharpens that known tension into something more "
    "precise: on our benchmark, the two failure modes are not merely in tension — they are "
    "mathematically inseparable by cosine alone. Every true-paraphrase pair has lower cosine "
    "similarity than every adversarial pair (Section VII-A). This is not a threshold-tuning "
    "problem; no threshold exists that solves it. We use this fact to reframe the project's "
    "contribution: rather than claiming one method \"wins,\" we map the achievable "
    "precision–robustness frontier across every method under one frozen, documented protocol, "
    "characterize what breaks the cosine step function (anchor overlap) and by how much, and "
    "validate every comparison statistically."
)
h2("Contributions")
bullet("A single frozen evaluation protocol (PROTOCOL.md / config.yaml) replacing prior "
       "mixed-threshold, mixed-run comparisons — the GPTCache baseline is now swept across "
       "46 thresholds exactly as AGSC is swept across its grid, so every method produces a "
       "curve, not a cherry-picked point.")
bullet("Discovery and precise quantification of a degenerate embedding-only floor: Category-A "
       "and Category-D cosine similarities are completely non-overlapping (0.3706–0.6499 vs. "
       "0.6506–0.9396), the mechanistic root cause of the whole precision/robustness tension.")
bullet("An explicit Pareto-frontier characterization over 356 (method, configuration) points, "
       "showing anchor choice (lexical YAKE vs. semantic KeyBERT) is a lever that moves along "
       "the frontier, not a mechanism that escapes it.")
bullet("Statistical validation absent from the original draft: paired-bootstrap 95% "
       "confidence intervals, McNemar's exact test, and a validation/test split protocol "
       "(thresholds tuned on 40% of the data, reported on the held-out 60%).")
bullet("A corrected results table: several numbers in the original hand-maintained reference "
       "table contained a copy-paste bug (recall values were silently overwritten with F1 "
       "values for three of four rows) — documented and fixed here (Section VI, CHANGES.md).")

# ── II. Related Work ────────────────────────────────────────────────────
h1("Related Work")
para(
    "GPTCache [1] popularized single-embedding-threshold semantic caching for LLM "
    "applications and is the baseline reproduced in this study. Subsequent systems have "
    "extended the caching *architecture* rather than the *decision rule*: MeanCache [7] "
    "targets user-centric, privacy-preserving caching with on-device storage across "
    "single-turn interactions, and SCALM [8] uses hierarchical semantic clustering to "
    "improve cache hit-rate and eviction policy, reporting substantial hit-rate gains over "
    "GPTCache. Neither targets the specific failure mode this paper studies — both still rely "
    "on an embedding-similarity acceptance decision and do not evaluate adversarial "
    "near-duplicate robustness as a first-class metric. This paper's contribution is "
    "orthogonal and could in principle be combined with either: we study what should count as "
    "a hit, not where or how the cache is stored or evicted."
)
para(
    "Keyword and keyphrase extraction methods provide a complementary, lower-dimensional "
    "signal of query intent. YAKE [2] is an unsupervised, statistics-only extractor that "
    "requires no model and runs in sub-millisecond time, but is purely lexical and cannot "
    "recognise synonymy. KeyBERT [3] extracts keyphrases by embedding candidate n-grams with "
    "a Sentence-BERT-family encoder [4] and ranking them by similarity to the full-query "
    "embedding; because keyphrases are compared via embedding similarity rather than string "
    "overlap in this work, KeyBERT-anchored overlap can register partial agreement even "
    "without shared tokens."
)
para(
    "NLI cross-encoders (here, DeBERTaV3-small [5], fine-tuned for entailment classification) "
    "reframe the cache-hit decision as textual entailment rather than embedding distance. "
    "Zero-shot LLM judges pose the decision directly to a language model; we evaluate a small "
    "open-weight model served locally via Ollama [6]."
)

# ── III. Problem Formulation ────────────────────────────────────────────
h1("Problem Formulation")
para(
    "Given a new query q_b and a cached query q_a, the cache-decision task is binary "
    "classification: predict ŷ ∈ {0,1}, 1 (“hit”) meaning the cached response for q_a may "
    "be safely reused for q_b. A false positive (hit when intent differs) returns an "
    "incorrect answer and is the more costly error in production; a false negative only "
    "costs one avoidable LLM call. This asymmetry is why Category D (adversarial pairs) is "
    "treated as the primary stress test throughout, and why Category-D false-positive rate, "
    "not F1, is this paper's headline robustness metric (Section VI)."
)

# ── IV. Dataset ──────────────────────────────────────────────────────────
h1("Dataset")
para(
    "The evaluation set (\"dataset_4\", SHA-256 7c9f828d…, frozen and hash-verified in "
    "PROTOCOL.md) contains 800 query pairs, 200 per category, built from 60 seed queries "
    "across six everyday support domains. GPT-4o-mini generated all paraphrase and "
    "adversarial pairs; OpenAI text-embedding-3-small cosine similarity was precomputed for "
    "every pair (Table I)."
)
switch_section(1)
make_table(
    ["Cat.", "Name", "Generation instruction", "GT", "Purpose"],
    [
        ["A", "Paraphrase", "Same intent, very different wording, no shared keywords", "1",
         "False-miss stress test"],
        ["B", "Near-identical", "Same intent, minor wording changes only", "1", "Sanity check"],
        ["C", "Unrelated", "Completely different intent and topic", "0", "Sanity check"],
        ["D", "Adversarial", "Similar words/structure, different intent/action "
         "(e.g. “cancel order” vs. “return order”)", "0", "Primary stress test"],
    ],
    widths=[0.35, 0.85, 3.0, 0.35, 2.45],
)
caption("Dataset category design (construct_dataset_v2.py). 200 pairs/category, 800 total.",
        prefix_bold="TABLE I. ")
switch_section(2)

# ── V. Methods ───────────────────────────────────────────────────────────
h1("Methods")
h2("Baseline: cosine-threshold caching (GPTCache-style)")
para(
    "Hit iff cosine(embed(q_a), embed(q_b)) ≥ τ. Under the unified protocol τ is swept over "
    "{0.50, 0.51, …, 0.95} (46 points) rather than fixed at a single value, so the baseline "
    "produces a full recall/robustness curve instead of one arbitrarily-chosen point."
)
h2("AGSC: anchor-guided two-stage decision")
para(
    "AGSC augments cosine similarity with anchor overlap from a small set of extracted "
    "keyphrases. Fig. 1 shows the pipeline; Algorithm 1 gives the decision rule "
    "(agsc_decision in evaluate_agsc_v4.py, imported and reused unmodified by every script "
    "in this protocol — anchor extraction and overlap scoring were not reimplemented)."
)
switch_section(1)
figure("agsc_pipeline_diagram.png", 6.6,
       "AGSC two-stage decision pipeline: anchor extraction and cosine similarity computed "
       "in parallel, combined with weight α, thresholded at τh.", 1)
code_box([
    "function agsc_decision(qa, qb, cosine_score,",
    "                        tau_a, alpha, tau_h, extractor):",
    "    Aa = get_anchors(qa, extractor)",
    "    Ab = get_anchors(qb, extractor)",
    "    overlap = compute_anchor_similarity(Aa, Ab, extractor)",
    "    if overlap < tau_a:            # Stage 1: pre-filter gate",
    "        return MISS, overlap, 0.0",
    "    combined = alpha*overlap + (1-alpha)*cosine_score",
    "    return (HIT if combined >= tau_h else MISS), overlap, combined",
])
caption("AGSC two-stage decision rule.", prefix_bold="Algorithm 1. ")
switch_section(2)
para(
    "Under the unified protocol, both alpha (anchor weight, 11 points) and tau_h (hit "
    "threshold, 7 points) are swept, at two tau_a pre-filter settings each (154 "
    "configurations per extractor). The non-zero tau_a values were chosen from the empirical "
    "overlap distribution rather than guessed: for YAKE, Category C (unrelated) overlap is "
    "exactly 0 for all 200 pairs, so tau_a=0.20 (the smallest frequently-occurring non-zero "
    "value) perfectly separates unrelated pairs; for KeyBERT, Category C's maximum overlap is "
    "0.3926, so tau_a=0.40 was set marginally above it, again perfectly separating unrelated "
    "pairs by construction (PROTOCOL.md §3)."
)
h2("NLI and local LLM — frozen reference points, not swept competitors")
para(
    "NLI (cross-encoder/nli-deberta-v3-small) and a local zero-shot LLM (gemma2:2b via "
    "Ollama, temperature 0.1) are each evaluated at exactly one frozen decision rule, "
    "reported once, and never re-tuned — they characterize what is achievable off the "
    "embedding/anchor frontier, not additional points competing for \"best F1\" in the "
    "swept-method comparison. NLI's rule is frozen to strict entailment (hit iff the "
    "argmax label is entailment), recomputed from previously cached per-class probabilities "
    "rather than re-running inference; the LLM's predictions are likewise reused from a "
    "prior full-dataset run (re-running 800 pairs live would take ≈11,500ms/pair ≈ 2.5 "
    "hours) — both caches were verified to cover all 800 pairs exactly before reuse."
)

# ── VI. Experimental Protocol ────────────────────────────────────────────
h1("Experimental Protocol")
para(
    "Every number in Section VII comes from one documented, reproducible run governed by "
    "PROTOCOL.md and config.yaml — no thresholds are hardcoded in any script. Splits: "
    "stratified 40%/60% validation/test (320/480 pairs, seed 42), used only for threshold "
    "selection (validation) and reporting (test); full-800 in-sample numbers are also kept, "
    "clearly labeled, for continuity. Tuning: each swept method's grid point is chosen on "
    "validation only, by two objectives — (1) maximize overall F1, and (2) minimize "
    "Category-D false-positive rate subject to overall recall ≥ 0.80 (a frozen, documented "
    "floor: a cache recovering under 80% of true hits is not a useful baseline regardless of "
    "robustness). The selected configuration's test-set numbers are what is reported as "
    "“tuned.” Statistics: paired bootstrap (n=1000, seed 42) for 95% CIs on F1 and Category-D "
    "FP-rate, and McNemar's exact test for paired significance on Category D."
)

# ── VII. Results ─────────────────────────────────────────────────────────
h1("Results")

h2("The embedding-only floor is a degenerate step function")
para(
    "The headline finding: under OpenAI text-embedding-3-small, Category-A (paraphrase) "
    "cosine similarity ranges [0.3706, 0.6499]; Category-D (adversarial) cosine similarity "
    "ranges [0.6506, 0.9396]. These ranges do not overlap — zero of 200 Category-A pairs "
    "reach the Category-D minimum, and zero of 200 Category-D pairs fall below the Category-A "
    "maximum. Every single adversarial pair is ranked more similar by cosine than every "
    "single true paraphrase. Consequently the baseline's own (recall, FP-rate) curve is a "
    "hard step, not a gradual trade-off: for τ ≥ 0.65, Category-A recall is exactly 0.0 across "
    "all 30 such τ values tested; for τ ≤ 0.64, Category-D FP-rate is exactly 1.0 across all "
    "15 such values. No τ in the swept grid achieves nonzero recall without accepting every "
    "single adversarial pair as a hit."
)
switch_section(1)
figure(f"{FIGS}/chart_nli_per_cat.png", 6.6,
       "Per-category accuracy, all methods, default configs. Categories are single-class by "
       "construction, so accuracy (never an undefined F1=0.00) is shown throughout.", 2)
switch_section(2)
para(
    "This reframes what “escaping the floor” means for AGSC (Section VII-C): it is not that "
    "anchor overlap finds a cleverer high-precision region of cosine space — it is that mixing "
    "in any signal with a different-shaped distribution than cosine is what makes an "
    "intermediate operating point possible at all, since cosine alone structurally cannot "
    "interpolate between its two extremes on this benchmark."
)

h2("Pareto frontier (356 configurations)")
switch_section(1)
figure(f"{FIGS}/pareto_frontier.png", 6.5,
       "Category-D FP-rate vs. Category-A recall for every swept (method, configuration) "
       "point plus the NLI/LLM reference points. Five points are non-dominated (Table II).", 3)
make_table(
    ["Method", "Config", "Cat-D FP-rate", "Cat-A recall"],
    [
        ["GPTCache", "tau=0.94", "0.000", "0.00"],
        ["GPTCache", "tau=0.95", "0.000", "0.00"],
        ["NLI (reference)", "strict", "0.390", "0.83"],
        ["Local LLM (reference)", "gemma2:2b", "0.595", "0.98"],
        ["AGSC-KeyBERT", "α=0.1,τh=0.4,τa=0", "1.000", "0.99"],
    ],
    widths=[1.7, 1.5, 1.1, 1.0],
)
caption("The 5-point Pareto frontier over all 356 swept configs (pareto_points.csv). The two "
        "GPTCache corners are the trivial “never hit” point; the AGSC-KeyBERT corner is the "
        "max-recall extreme (FP-rate=1.0 — not a practically useful operating point, but "
        "non-dominated by definition since no other config matches its recall).",
        prefix_bold="TABLE II. ")
switch_section(2)

h2("Tuned operating points (validation-selected, test-reported)")
switch_section(1)
make_table(
    ["Method", "Objective", "Test P", "Test R", "Test F1", "Test Cat-D FP"],
    [
        ["GPTCache", "max F1", "0.653", "0.942", "0.771", "1.000"],
        ["AGSC-YAKE", "max F1 / min-FP*", "0.665", "0.992", "0.796", "1.000"],
        ["AGSC-KeyBERT", "max F1", "0.665", "0.992", "0.796", "1.000"],
        ["AGSC-KeyBERT", "min Cat-D FP (R≥0.8)", "0.626", "0.817", "0.709", "0.975"],
        ["NLI", "reference (untuned)", "0.814", "0.896", "0.853", "0.408"],
        ["Local LLM", "reference (untuned)", "0.769", "0.988", "0.865", "0.592"],
    ],
    widths=[1.2, 1.5, 0.65, 0.65, 0.65, 1.05],
)
caption("Test-split (n=480) metrics for each method's validation-selected configuration "
        "(tuned_operating_points.csv). *AGSC-YAKE's two objectives selected the identical "
        "grid point — see §VII-C.", prefix_bold="TABLE III. ")
switch_section(2)
mixed([
    ("F1-maximization is actively dangerous here. ", {"bold": True}),
    ("Every swept method's F1-optimal validation configuration lands at the most permissive "
     "threshold available in its grid, and every one has Category-D FP-rate ≈ 1.0. On the "
     "validation fold, every single AGSC-YAKE configuration that clears the 0.80 recall floor "
     "has FP-rate exactly 1.0 — the moment the threshold tightens enough to reduce FP-rate at "
     "all, recall collapses to ≈0.07. There is no middle ground within the swept grid for "
     "YAKE: it is closer to an all-or-nothing switch than a gradual trade-off. This is why "
     "Category-D FP-rate, not F1, must be the metric that decision-rule thresholds are chosen "
     "against in any deployment where adversarial queries are expected.", {}),
])

h2("Statistical validation and the KeyBERT-vs-YAKE reconciliation")
switch_section(1)
make_table(
    ["Operating point", "Split", "F1 [95% CI]", "Cat-D FP [95% CI]"],
    [
        ["GPTCache, default τ=0.7", "full", "0.518 [.474,.562]", "0.845 [.795,.890]"],
        ["AGSC-YAKE, default", "full", "0.486 [.439,.530]", "0.570 [.500,.635]"],
        ["AGSC-KeyBERT, default", "full", "0.732 [.702,.765]", "0.995 [.985,1.00]"],
        ["AGSC-KeyBERT, tuned min-FP", "test", "0.709 [.667,.750]", "0.975 [.942,1.00]"],
        ["NLI, reference", "test", "0.853 [.818,.884]", "0.408 [.325,.500]"],
        ["Local LLM, reference", "test", "0.865 [.834,.895]", "0.592 [.500,.683]"],
    ],
    widths=[1.85, 0.55, 1.35, 1.35],
)
caption("Paired-bootstrap 95% confidence intervals (n=1000), selected operating points "
        "(stats_bootstrap.csv).", prefix_bold="TABLE IV. ")
switch_section(2)
para(
    "McNemar's exact test on Category D (test split, n=120): AGSC-KeyBERT's best achievable "
    "robustness configuration is significantly worse than NLI (69 pairs where NLI is right "
    "and KeyBERT is wrong, vs. 1 the reverse; p=1.2×10⁻¹⁹). AGSC-YAKE's F1-tuned "
    "configuration is statistically indistinguishable from the F1-tuned GPTCache baseline on "
    "Category D (0 discordant pairs, p=1) — both accept literally all 120 test-split "
    "adversarial pairs at their respective F1-optimal thresholds, so there is nothing for the "
    "test to distinguish (stats_mcnemar.txt)."
)
para(
    "Reconciling KeyBERT vs. YAKE explicitly, at both default and tuned configurations: "
    "AGSC-KeyBERT is the paraphrase-recall-strong variant (Cat-A recall 0.73 default, 0.98 "
    "tuned) but the worse adversarial-robustness variant (Cat-D FP-rate ≈0.98–1.00 at every "
    "configuration tested). AGSC-YAKE is more adversarially robust only at recall levels below "
    "the 0.80 usability floor (Cat-D FP-rate 0.57 at its low-recall default); once tuned to a "
    "usable recall, YAKE and KeyBERT converge to identical, and identically poor, Category-D "
    "behavior (both FP-rate 1.00 at their shared F1-optimal point). This is sharper than — "
    "though consistent with — the original draft's framing that each extractor “wins on one "
    "axis”: the trade-off is closer to all-or-nothing than a smooth compromise."
)

h2("Error overlap: AGSC-KeyBERT vs. NLI on Category D")
switch_section(1)
make_table(
    ["", "NLI: FP", "NLI: correct reject"],
    [["KeyBERT: FP", "48", "1"], ["KeyBERT: correct reject", "69", "2"]],
    widths=[1.6, 1.1, 1.6],
)
caption("Category-D test pairs (n=120) by whether each method produced a false positive "
        "(error_overlap_catD.csv).", prefix_bold="TABLE V. ")
switch_section(2)
para(
    "Of 118 Category-D test pairs either method got wrong, 48 (41%) are wrong for both — a "
    "genuine shared-difficulty core — but 69 (58%) are wrong for KeyBERT alone against just 1 "
    "for NLI alone. NLI resolves a specific, large class of adversarial pairs that "
    "overlap-based scoring structurally cannot, which is the direct empirical motivation for "
    "the cascade architecture proposed in Section VIII: a fast anchor/cosine pre-filter "
    "handling the easy majority, escalating only uncertain pairs to NLI, would inherit NLI's "
    "advantage on the 69-pair gap without paying its ~49ms/pair cost on every lookup."
)

h2("Precision-recall envelopes, latency, and cost")
switch_section(1)
figure(f"{FIGS}/pr_curves.png", 6.5,
       "Precision-recall envelope: GPTCache's tau-sweep vs. the Pareto-efficient subset of "
       "each AGSC extractor's alpha/tau_h/tau_a grid (full 800 pairs).", 4)
make_table(
    ["Method", "Mean (ms)", "p95 (ms)", "n"],
    [
        ["YAKE anchor extraction", "2.10", "3.59", "100"],
        ["KeyBERT anchor extraction", "73.67", "91.44", "100"],
        ["KeyBERT + anchor-embed. sim. (full stage)", "104.73", "119.65", "100"],
        ["NLI DeBERTa-v3-small (per pair)", "49.28", "—", "800"],
        ["Local LLM gemma2:2b, Ollama (per pair)", "11,514", "—", "800"],
        ["GPT-4o API call (reference range)", "2,000–5,000", "—", "—"],
    ],
    widths=[3.0, 0.95, 0.95, 0.9],
)
caption("Latency benchmark, single-machine CPU (measure_latency.py; unaffected by the "
        "protocol unification — timing does not depend on decision threshold).",
        prefix_bold="TABLE VI. ")
figure(f"{FIGS}/chart_cost_vs_f1.png", 5.6,
       "F1 (unified, corrected numbers) vs. estimated marginal cost per 1M lookups.", 5)
switch_section(2)
para(
    "The local LLM judge, despite zero API cost, was over 2–5× slower per pair than a cloud "
    "GPT-4o call in this study's environment and ≈230× slower than the NLI cross-encoder — "
    "almost certainly CPU-only local inference rather than a property of small LLMs, but it "
    "materially affects viability as a per-lookup decision layer where added latency directly "
    "offsets the latency the cache is meant to save."
)

# ── VIII. Discussion ─────────────────────────────────────────────────────
h1("Discussion")
para(
    "The degenerate-floor finding (Section VII-A) explains every other result in this paper. "
    "Because cosine alone cannot interpolate between “no recall” and “accept all "
    "adversarial pairs,” any method that improves on the baseline must do so by mixing in a "
    "signal whose distribution over Categories A and D is not perfectly separated the same "
    "way. Anchor overlap qualifies — YAKE and KeyBERT overlap distributions for A and D are "
    "not cleanly separated (KeyBERT: Cat-A mean overlap 0.562, Cat-D mean overlap 0.824 — "
    "close but not disjoint) — which is exactly why mixing it in produces graduated, if not "
    "excellent, intermediate operating points instead of another step function. This also "
    "predicts, correctly, that KeyBERT (whose overlap distributions for A and D are closer "
    "together than YAKE's) buys more paraphrase recall and less robustness than YAKE: a "
    "noisier-but-more-permissive signal recovers more of Category A precisely because it "
    "fails to cleanly separate D."
)
para(
    "Read together, Tables II–V support a stronger claim than “AGSC helps”: no signal tested "
    "here — cosine, lexical anchors, semantic anchors, or NLI — fully escapes the "
    "precision/robustness tension; each occupies a different point on the same frontier. NLI "
    "sits furthest toward the robust end among embedding/overlap-adjacent methods (Table IV), "
    "significantly so (McNemar p=1.2×10⁻¹⁹), but at roughly 25× the latency of the AGSC "
    "anchor stage. The error-overlap result (Section VII-D) sharpens this into an actionable "
    "design: since NLI's advantage over KeyBERT concentrates in a large (69/120), specific "
    "set of pairs rather than being spread evenly, a cascade — fast anchor/cosine pre-filter "
    "for the low-ambiguity majority (Categories B and C, and the fraction of A/D it resolves "
    "confidently), escalating only uncertain pairs to NLI — could inherit most of NLI's "
    "Category-D advantage while paying its latency cost rarely rather than on every lookup. "
    "This is future work (Section X), not a result reported here."
)

# ── IX. Limitations ──────────────────────────────────────────────────────
h1("Limitations")
bullet("Dataset scale and provenance: 800 pairs (200/category) from 60 seed queries is small "
       "for statistical robustness, and both paraphrases and adversarial pairs were generated "
       "by GPT-4o-mini rather than sourced from real user traffic — the dataset may inherit "
       "systematic phrasing habits of that generator model, including the striking Cat-A/Cat-D "
       "cosine separation itself, which future work should verify is not an artifact of the "
       "generation prompts (Section X).")
bullet("Domain and language skew: all seed queries are English-language, India-centric "
       "customer-support/FAQ style questions across six domains; untested elsewhere.")
bullet("Grid resolution and frozen choices: the tau_h step (0.05) and the 0.80 recall floor "
       "are documented, frozen choices (PROTOCOL.md §6), not the result of a finer joint "
       "search — a coarser or finer grid could reveal intermediate operating points this "
       "protocol's grid steps over, particularly for AGSC-YAKE's apparent all-or-nothing cliff.")
bullet("Single local-LLM model and hardware configuration: only gemma2:2b was evaluated "
       "end-to-end; four additional candidates remain in evaluate_llm.py's registry, and the "
       "11.5s/pair latency figure is specific to the CPU used for this study.")
bullet("NLI and the local LLM are single frozen reference points by design (Section V-C) — "
       "no threshold tuning or grid search was applied to them, so their position in Tables "
       "II–IV should not be read as \"the best achievable\" for either method class, only as "
       "one documented, reproducible operating point each.")
bullet("No causal claim: the anchor-overlap mechanism is shown to move along the frontier, "
       "not proven to be the only or optimal way to do so — other non-cosine signals (e.g. "
       "lexical edit distance, learned rerankers) are not evaluated here.")

# ── X. Conclusion and Future Work ────────────────────────────────────────
h1("Conclusion and Future Work")
para(
    "Under one frozen, documented protocol, we found the cosine-threshold baseline is not "
    "merely imprecise on this benchmark but degenerate: Category-A and Category-D cosine "
    "similarities do not overlap, so no threshold buys paraphrase recall without accepting "
    "every adversarial pair. Anchor overlap (YAKE or KeyBERT) breaks this step function and "
    "makes graduated operating points possible — KeyBERT trading toward recall, YAKE toward "
    "robustness — but neither extractor, nor any config in a 356-point grid, escapes the "
    "underlying frontier; NLI sits further toward the robust end, significantly so, at "
    "materially higher latency. F1 alone is a misleading objective here: it selects the most "
    "permissive threshold for every swept method, each with near-total adversarial exposure."
)
para(
    "Priority next steps: (1) prototype and benchmark the cascade architecture proposed in "
    "Section VIII; (2) jointly grid-search tau_a/alpha/tau_h at finer resolution, "
    "specifically around AGSC-YAKE's apparent all-or-nothing cliff (Section VII-C); (3) test "
    "whether the Cat-A/Cat-D cosine separation replicates on human-authored adversarial "
    "pairs, to rule out a GPT-4o-mini generation artifact; (4) evaluate the remaining local "
    "LLM candidates and profile GPU inference latency; (5) extend statistical validation "
    "(paired bootstrap, McNemar) to every cell of Table III, not only the highlighted rows."
)

# ── References ───────────────────────────────────────────────────────────
h1_unnumbered("References")
refs = [
    "[1] F. Bang, “GPTCache: An open-source semantic cache for LLM applications enabling "
    "faster answers and cost savings,” in Proc. 3rd Workshop for Natural Language Processing "
    "Open Source Software (NLP-OSS), 2023, pp. 212–218.",
    "[2] R. Campos, V. Mangaravite, A. Pasquali, A. M. Jorge, C. Nunes, and A. Jatowt, "
    "“YAKE! Keyword extraction from single documents using multiple local features,” "
    "Information Sciences, vol. 509, pp. 257–289, 2020.",
    "[3] M. Grootendorst, “KeyBERT: Minimal keyword extraction with BERT,” v0.3.0, "
    "Zenodo, 2020, doi: 10.5281/zenodo.4461265.",
    "[4] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese "
    "BERT-networks,” in Proc. EMNLP-IJCNLP, 2019, pp. 3982–3992.",
    "[5] P. He, J. Gao, and W. Chen, “DeBERTaV3: Improving DeBERTa using ELECTRA-style "
    "pre-training with gradient-disentangled embedding sharing,” arXiv:2111.09543, 2021 "
    "(ICLR 2023).",
    "[6] Ollama, “Local large language model runtime.” [Online]. Available: https://ollama.com",
    "[7] W. Gill, M. Elidrisi, P. Kalapatapu, A. Ahmed, A. Anwar, and M. A. Gulzar, "
    "“MeanCache: User-centric semantic caching for LLM web services,” in Proc. IEEE 39th "
    "Int. Parallel and Distributed Processing Symp. (IPDPS), 2025. arXiv:2403.02694.",
    "[8] J. Li et al., “SCALM: Towards semantic caching for automated chat services with "
    "large language models,” 2024. arXiv:2406.00025.",
]
for r in refs:
    para(r, size=8.5, align="left", space_after=4)

doc.save("AGSC_Research_Paper.docx")
print("Wrote AGSC_Research_Paper.docx (v2, unified protocol)")
