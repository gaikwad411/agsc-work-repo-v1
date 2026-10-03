"""
Builds AGSC_Research_Paper.docx (v2, revision 2) — IEEE-conference-like
two-column layout. Content is driven by the unified evaluation protocol;
see ../generate_dataset/PROTOCOL.md for the protocol spec itself (that
reference lives here in the build script, deliberately NOT in the paper
body, which cites only Tables/Sections and a code-repository pointer).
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

# A4 (210 x 297 mm), per the PCEMS CFP. Margins follow the IEEE A4
# conference template: 0.75in top, 0.71in bottom, 0.62in left/right.
PAGE_W, PAGE_H = Inches(8.27), Inches(11.69)
MARGIN_TOP, MARGIN_BOTTOM = Inches(0.75), Inches(0.71)
MARGIN_SIDE = Inches(0.62)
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
    sec.left_margin = sec.right_margin = MARGIN_SIDE
    sec.top_margin = MARGIN_TOP
    sec.bottom_margin = MARGIN_BOTTOM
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

# ── Title (24 pt regular, centered — matches the IEEE reference layout) ──
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.paragraph_format.space_after = Pt(4)
r = p.add_run("Anchor-Guided Semantic Caching: Mapping the")
r.font.name = FONT
r.font.size = Pt(24)
r.font.color.rgb = BLACK
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(12)
r = p.add_run("Precision–Robustness Frontier for LLM Query Caching")
r.font.name = FONT
r.font.size = Pt(24)
r.font.color.rgb = BLACK


# ── Author block: two side-by-side entries in a borderless table ──────────
def author_block(authors):
    """authors: list of dicts with name / dept / institute / city / email."""
    t = doc.add_table(rows=1, cols=len(authors))
    t.autofit = False
    # strip all borders — this table is a layout device, not a visible table
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        borders.append(el)
    tblPr.append(borders)

    for i, a in enumerate(authors):
        cell = t.rows[0].cells[i]
        cell.width = Inches(3.5)
        cell.text = ""
        lines = [
            (a["name"], 11, False),
            (a["dept"], 10, True),
            (a["institute"], 10, True),
            (a["city"], 10, False),
        ]
        if a.get("email"):
            lines.append((a["email"], 10, False))
        for j, (text, size, ital) in enumerate(lines):
            par = cell.paragraphs[0] if j == 0 else cell.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            run = par.add_run(text)
            run.italic = ital
            run.font.name = FONT
            run.font.size = Pt(size)
    return t


author_block([
    {"name": "Sachin Vilas Gaikwad",
     "dept": "Department of Electronics and Communication Engineering",
     "institute": "Visvesvaraya National Institute of Technology (VNIT)",
     "city": "Nagpur, India",
     "email": "mt24aai195@vnit.ac.in"},
    {"name": "Dr. Meera Dhabu",
     "dept": "Department of Computer Science and Engineering",
     "institute": "Visvesvaraya National Institute of Technology (VNIT)",
     "city": "Nagpur, India"},
])
doc.add_paragraph().paragraph_format.space_after = Pt(8)

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 (two columns)
# ══════════════════════════════════════════════════════════════════════════
switch_section(2)

mixed([("Abstract— ", {"bold": True, "italic": True}),
       ("Semantic caching reuses a cached LLM response when a new query means the same thing "
        "as an earlier one. Most systems decide this by thresholding embedding cosine "
        "similarity. We show that signal can break down completely. On a benchmark where "
        "paraphrases (Category A) are written to share no keywords and adversarial pairs "
        "(Category D) are written to share surface form, every Category-A cosine similarity "
        "(max 0.6499) falls below every Category-D cosine similarity (min 0.6506). The "
        "categories do not overlap at all, so one threshold gives either zero paraphrase "
        "recall or total adversarial acceptance, and nothing in between. This is an effect of "
        "how the data was built, and we treat it as such. We then map the precision–robustness "
        "trade-off as a Pareto frontier over 354 swept configurations of two anchor-guided "
        "extensions plus two reference points (356 points total), with paired-bootstrap "
        "intervals and McNemar's exact test. No interior AGSC configuration reaches that "
        "frontier. The strongest positive result is diagnostic: NLI beats AGSC's best "
        "robustness point by a wide margin (McNemar p=1.2×10⁻¹⁹), resolving 69 of 120 "
        "adversarial pairs that overlap scoring cannot. That gap is the case for a cascade, "
        "not for a single winner-take-all rule.", {"bold": True})], size=9)

mixed([("Index Terms— ", {"bold": True, "italic": True}),
       ("semantic caching, Pareto frontier, keyword extraction, keyphrase embeddings, natural "
        "language inference, cross-encoders, statistical validation, small language models",
        {"bold": True})], size=9)

# ── I. Introduction ─────────────────────────────────────────────────────
h1("Introduction")
para(
    "LLM applications see the same question asked many different ways. Semantic caching "
    "exploits this: store the response, and reuse it when a new query means the same thing as "
    "one already cached. The standard implementation, GPTCache [1], embeds each query and "
    "calls it a hit when cosine similarity clears a fixed threshold. That rule has to do two "
    "jobs at once. It must accept paraphrases that share no words but share intent, and reject "
    "near-duplicates that share words but not intent. One threshold cannot do both."
)
para(
    "On our benchmark the two failure modes are not just in tension. They are fully separated "
    "in the wrong direction: every true paraphrase scores lower on cosine than every "
    "adversarial pair (Section VII-A). We want to be careful about what that means. It follows "
    "almost mechanically from how the two categories were written (Table I: paraphrases "
    "prompted to share no keywords, adversarial pairs prompted to share surface form). It is "
    "not evidence that cosine can never separate paraphrase from adversarial intent in "
    "general. Section VII-A states that caveat where the result appears, and testing it "
    "directly is our top follow-up experiment."
)
para(
    "What the result does give us is a clean case for changing the question. Instead of asking "
    "which method wins, we map the precision–robustness frontier that is actually reachable. "
    "Every method runs under one frozen protocol, every threshold is swept, and every "
    "comparison is checked statistically. We also measure what breaks the cosine step "
    "function, and by how much."
)
h2("Contributions")
bullet("A single frozen evaluation protocol replacing prior mixed-threshold, mixed-run "
       "comparisons — the GPTCache baseline is now swept across 46 thresholds exactly as AGSC "
       "is swept across its grid, so every method produces a curve, not a cherry-picked point.")
bullet("Precise quantification, on this constructed benchmark, of a degenerate embedding-only "
       "floor: Category-A and Category-D cosine similarities are completely non-overlapping "
       "(0.3706–0.6499 vs. 0.6506–0.9396). We identify the category-generation prompts (Table "
       "I) as the most likely direct cause and name the replication needed to confirm or "
       "rule out a benchmark-construction artifact before this is read as a general property "
       "of embedding-based caching (Section VII-A, Section X).")
bullet("An explicit Pareto-frontier characterization over 356 (method, configuration) points, "
       "showing anchor choice (lexical YAKE vs. semantic KeyBERT) moves along the frontier "
       "but that no interior AGSC configuration reaches it — the frontier on this benchmark is "
       "held entirely by the trivial baseline corners and the two reference methods "
       "(Section VIII).")
bullet("Statistical validation absent from the original draft: paired-bootstrap 95% "
       "confidence intervals, McNemar's exact test, and a validation/test split protocol "
       "(thresholds tuned on 40% of the data, reported on the held-out 60%).")
bullet("The paper's strongest positive result: an error-overlap analysis showing NLI resolves "
       "a large, specific class of Category-D adversarial pairs (69 of 120) that anchor-overlap "
       "scoring structurally cannot, which we use as direct, quantified motivation for a "
       "cascade architecture rather than a single winner-take-all decision rule "
       "(Section VII-E, Section VIII).")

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
    "The evaluation set (frozen and hash-verified; SHA-256 7c9f828d…) contains 800 query "
    "pairs, 200 per category, built from 60 seed queries "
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
caption("Dataset category design. 200 pairs/category, 800 total. The Category-A and "
        "Category-D generation instructions push surface-form similarity in opposite "
        "directions, which is the likely direct cause of the cosine separation reported in "
        "Section VII-A.", prefix_bold="TABLE I. ")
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
    "keyphrases. Fig. 1 shows the pipeline and Algorithm 1 gives the two-stage decision rule; "
    "the anchor-extraction and overlap-scoring implementations are shared unmodified across "
    "every experiment reported here, so all configurations differ only in their threshold "
    "parameters."
)
switch_section(1)
figure("agsc_pipeline_diagram.png", 5.4,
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
    "pairs by construction."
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
    "Every number in Section VII comes from one documented, reproducible run under a single "
    "frozen protocol: one dataset, one random seed (42), and one decision rule per method, "
    "with every threshold declared in a machine-readable configuration rather than hardcoded. "
    "Splits: "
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
para(
    "The dataset, the frozen protocol specification, all per-pair predictions for every swept "
    "configuration, and the analysis and figure-generation code are available in the "
    "accompanying code and data repository, which is the authoritative reference for exact "
    "reproduction of every number and figure reported here."
)

# ── VII. Results ─────────────────────────────────────────────────────────
h1("Results")

h2("The embedding-only floor is a degenerate step function, by construction")
para(
    "The headline finding: under OpenAI text-embedding-3-small, Category-A (paraphrase) "
    "cosine similarity ranges [0.3706, 0.6499]; Category-D (adversarial) cosine similarity "
    "ranges [0.6506, 0.9396]. These ranges do not overlap — zero of 200 Category-A pairs "
    "reach the Category-D minimum, and zero of 200 Category-D pairs fall below the Category-A "
    "maximum, a gap of only 0.0007 separating the two ranges. "
)
mixed([
    ("Construction caveat, stated here rather than deferred. ", {"bold": True}),
    ("This separation belongs to this benchmark. It is not a discovered property of semantic "
     "caching in general, and it follows closely from how the categories were written "
     "(Table I). Category A was prompted for \"very different wording, no shared keywords.\" "
     "Category D was prompted for \"similar words/structure, different intent.\" Cosine "
     "similarity is driven heavily by surface form, so those two instructions push it in "
     "opposite directions almost by design. The margin is 0.0007 across exactly 400 pairs, "
     "which is thin enough to make the point on its own. We read this as a benchmark that "
     "isolates the underlying mechanism cleanly — cosine conflates lexical overlap with "
     "intent — and not as evidence that no cosine threshold could ever separate paraphrase "
     "from adversarial intent anywhere. Replicating on human-authored or differently generated "
     "adversarial pairs would settle it, and that is our highest-priority next experiment "
     "(Section X).", {}),
])
para(
    "Within this benchmark, every single adversarial pair is ranked more similar by cosine "
    "than every single true paraphrase, so the baseline's own (recall, FP-rate) curve here is "
    "a hard step, not a gradual trade-off: for τ ≥ 0.65, Category-A recall is exactly 0.0 "
    "across all 31 such τ values tested; for τ ≤ 0.64, Category-D FP-rate is exactly 1.0 "
    "across all 15 such values. No τ in the swept grid achieves nonzero recall without "
    "accepting every single adversarial pair as a hit, on this dataset."
)
figure(f"{FIGS}/chart_nli_per_cat.png", 3.4,
       "Default-configuration trade-off for all five methods: Category-A recall (paraphrase "
       "recovery — higher is better) against Category-D false-positive rate (adversarial "
       "robustness — lower is better), so the best region is bottom-right. Stars mark the two "
       "frozen reference points. The sanity-check categories (B, C) are omitted because every "
       "method scores ≈1.0 on them by construction (Table I); all the discriminating variation "
       "lives in A and D.", 2)
para(
    "This reframes what “escaping the floor” means for AGSC (Section VII-B): it is not that "
    "anchor overlap finds a cleverer high-precision region of cosine space — it is that mixing "
    "in any signal with a different-shaped distribution than cosine is what makes an "
    "intermediate operating point possible at all, since cosine alone cannot interpolate "
    "between its two extremes on this benchmark. Fig. 2 also shows why the baseline and "
    "AGSC-YAKE are easy to confuse at default settings: both sit at exactly zero Category-A "
    "recall, differing only in their Category-D exposure (0.845 vs. 0.570)."
)

h2("Pareto frontier (356 points)")
figure(f"{FIGS}/pareto_frontier.png", 3.4,
       "Category-D false-positive rate (lower is better) against Category-A recall (higher is "
       "better) for every swept (method, configuration) point plus the two reference points. "
       "The dashed line joins the five non-dominated points (Table II).", 3)
switch_section(1)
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
caption("The 5-point Pareto frontier over all 354 swept configurations plus the two reference "
        "points. The two GPTCache "
        "corners are the trivial “never hit” point; the AGSC-KeyBERT corner is the "
        "max-recall extreme (FP-rate=1.0 — not a practically useful operating point, but "
        "non-dominated by definition since no other configuration matches its recall). No "
        "interior AGSC configuration is non-dominated (Section VIII).",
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
caption("Test-split (n=480) metrics for each method's validation-selected configuration. "
        "*AGSC-YAKE's two objectives selected the identical grid point (§VII-C). The "
        "coinciding rows are a real result, not a transcription error: both AGSC extractors' "
        "F1-optimal configurations collapse to α=0 (pure cosine at τh=0.4), making them "
        "literally the same classifier and giving byte-identical predictions; the GPTCache row "
        "is close but distinct, since its own F1-optimal threshold is τ=0.5, differing on 18 of "
        "480 test pairs.", prefix_bold="TABLE III. ")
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
caption("Paired-bootstrap 95% confidence intervals (n=1000), selected operating points.",
        prefix_bold="TABLE IV. ")
switch_section(2)
para(
    "McNemar's exact test on Category D (test split, n=120): AGSC-KeyBERT's best achievable "
    "robustness configuration is significantly worse than NLI (69 pairs where NLI is right "
    "and KeyBERT is wrong, vs. 1 the reverse; p=1.2×10⁻¹⁹). AGSC-YAKE's F1-tuned "
    "configuration is statistically indistinguishable from the F1-tuned GPTCache baseline on "
    "Category D (0 discordant pairs, p=1) — both accept literally all 120 test-split "
    "adversarial pairs at their respective F1-optimal thresholds, so there is nothing for the "
    "test to distinguish."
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
    [["KeyBERT: FP", "48", "69"], ["KeyBERT: correct reject", "1", "2"]],
    widths=[1.6, 1.1, 1.6],
)
caption("Category-D test pairs (n=120) by whether each method produced a false positive. "
        "AGSC-KeyBERT is at its tuned minimum-FP configuration; NLI at its frozen reference "
        "operating point.", prefix_bold="TABLE V. ")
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
figure(f"{FIGS}/pr_curves.png", 3.4,
       "Precision-recall envelope: GPTCache's τ-sweep vs. the Pareto-efficient subset of "
       "each AGSC extractor's α/τh/τa grid, over the full 800 pairs. The NLI and local-LLM "
       "stars are their full-800 default operating points, so they differ slightly from the "
       "held-out test-split values in Tables III–IV.", 4)
figure(f"{FIGS}/chart_cost_vs_f1.png", 3.4,
       "F1 vs. estimated marginal cost per 1M lookups, full 800 pairs at each method's "
       "default configuration (again, slightly different from the test-split F1 in "
       "Tables III–IV).", 5)
switch_section(1)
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
caption("Latency benchmark, single-machine CPU. Unaffected by the protocol unification, since "
        "timing does not depend on the decision threshold.", prefix_bold="TABLE VI. ")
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
    "adversarial pairs” on this benchmark, any method that improves on the baseline here must "
    "do so by mixing in a signal whose distribution over Categories A and D is not perfectly "
    "separated the same way. Anchor overlap qualifies — YAKE and KeyBERT overlap distributions for A and D are "
    "not cleanly separated (KeyBERT: Cat-A mean overlap 0.562, Cat-D mean overlap 0.824 — "
    "close but not disjoint) — which is exactly why mixing it in produces graduated, if not "
    "excellent, intermediate operating points instead of another step function. This also "
    "predicts, correctly, that KeyBERT (whose overlap distributions for A and D are closer "
    "together than YAKE's) buys more paraphrase recall and less robustness than YAKE: a "
    "noisier-but-more-permissive signal recovers more of Category A precisely because it "
    "fails to cleanly separate D."
)
mixed([
    ("No interior AGSC configuration is Pareto-optimal on this benchmark. ", {"bold": True}),
    ("Table II implies this, so we will say it directly. Across all 354 swept configurations "
     "and the two reference points, the non-dominated set holds five "
     "points. Two are trivial GPTCache corners at τ≥0.94, where the cache never fires and so "
     "scores zero false positives and zero recall. Two are the reference points. The last is "
     "one AGSC-KeyBERT extreme at FP-rate=1.0, non-dominated only because nothing else matches "
     "its recall. Every interior AGSC point — every setting that actually trades recall against "
     "robustness the way a deployment would want — is dominated, and dominated by NLI. So "
     "anchor overlap does interpolate where cosine cannot (Section VII-A), but that "
     "interpolation is not competitive with entailment classification on this data. AGSC turns "
     "a switch into a dial. The dial is worth having. Every setting of it still loses to "
     "another method.", {}),
])
para(
    "Read together, Tables II–V therefore support a more useful claim than “AGSC helps”: no "
    "signal tested here — cosine, lexical anchors, semantic anchors, or NLI — fully escapes "
    "the precision/robustness tension, and among them NLI sits furthest toward the robust end "
    "(Table IV), significantly so (McNemar p=1.2×10⁻¹⁹), but at roughly 25× the latency of the "
    "AGSC anchor stage. That latency gap is what keeps the anchor methods relevant despite "
    "being dominated on accuracy, and it is what makes the error-overlap structure "
    "(Section VII-E) the most actionable result in the paper: NLI's advantage over KeyBERT is "
    "not spread evenly across Category D but concentrated in a large, specific set of 69 of "
    "120 pairs, against just 1 pair where KeyBERT is right and NLI wrong. A cascade — fast "
    "anchor/cosine pre-filter for the low-ambiguity majority, escalating only uncertain pairs "
    "to NLI — could therefore inherit most of NLI's Category-D advantage while paying its "
    "latency cost on a small minority of lookups rather than all of them. Quantifying that "
    "trade-off (what fraction escalates, at what accuracy and what mean latency) is the "
    "natural next step (Section X); it is proposed here, not measured."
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
bullet("Grid resolution and frozen choices: the τh step (0.05) and the 0.80 recall floor "
       "are documented, frozen choices, not the result of a finer joint search — a coarser or "
       "finer grid could reveal intermediate operating points this grid steps over, "
       "particularly for AGSC-YAKE's apparent all-or-nothing cliff.")
bullet("Single local-LLM model and hardware configuration: only gemma2:2b was evaluated "
       "end-to-end, and the 11.5s/pair latency figure is specific to the CPU used for this "
       "study; four further small open-weight candidates remain unevaluated.")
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
    "Our clearest positive result is diagnostic rather than architectural. NLI resolves a "
    "large and specific class of Category-D pairs — 69 of 120 — that anchor-overlap scoring "
    "structurally cannot. The gap is wide and consistent (McNemar p=1.2×10⁻¹⁹). That points at "
    "a concrete design: send the easy majority through a fast anchor/cosine pre-filter, and "
    "escalate only the uncertain pairs to NLI. The cascade, not any single decision rule "
    "evaluated here, is what we would build next."
)
para(
    "That result sits on top of a benchmark-scoped finding that must be read with its "
    "construction caveat attached (Section VII-A): on this dataset, Category-A and Category-D "
    "cosine similarities do not overlap, so no threshold in our grid buys paraphrase recall "
    "without accepting every adversarial pair. This is close to a designed consequence of the "
    "category-generation prompts (Table I), not an established general property of "
    "embedding-based caching. Anchor overlap (YAKE or KeyBERT) breaks the resulting step "
    "function and makes graduated operating points possible on this benchmark — KeyBERT "
    "trading toward recall, YAKE toward robustness — but neither extractor, nor any "
    "configuration in a 356-point grid, reaches the Pareto frontier itself (Section VIII); "
    "F1 alone is also a misleading objective here, since it selects the most permissive "
    "threshold for every swept method, each with near-total adversarial exposure."
)
para(
    "Priority next steps: (1) test whether the Cat-A/Cat-D cosine separation replicates on "
    "human-authored or differently-generated adversarial pairs — the direct test of whether "
    "Section VII-A's finding is a GPT-4o-mini generation artifact or a broader property, and "
    "the single highest-priority follow-up; (2) prototype and benchmark the cascade "
    "architecture motivated in Section VIII; (3) jointly grid-search the anchor pre-filter, "
    "weight, and hit threshold at finer resolution, specifically around AGSC-YAKE's apparent "
    "all-or-nothing cliff (Section VII-C); (4) evaluate the remaining local LLM candidates and "
    "profile GPU inference latency; (5) extend statistical validation to every operating point "
    "in Table III, not only the highlighted rows."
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
