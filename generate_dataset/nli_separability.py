"""
AGSC — Is NLI entailment a better proxy than cosine? (A vs D separability)
==========================================================================
Turns the single return/exchange anecdote from agsc_cli_v2.py into a measured
claim: does bidirectional min-entailment separate Cat A (same intent) from
Cat D (intent flip) on dataset_4, or does it inherit the same overlap/inversion
that cosine has?

CLAIM UNDER TEST
  NLI (logical entailment) is a proxy for the wrong quantity, same as cosine.
  Cat D pairs will NOT score reliably lower on min-entailment than Cat A pairs,
  so no NLI threshold cleanly separates the classes: "cosine inversion,
  reproduced in NLI space".

The script is written so the claim CAN FAIL. The verdict is computed from the
numbers, not asserted. If min-entailment separates A from D well, it says so
and calls the result a partial win for NLI.

READ THIS BEFORE QUOTING THE COSINE AUC
  dataset_4's categories are DEFINED BY COSINE BANDS — Cat A spans
  0.371-0.650 and Cat D spans 0.651-0.940, disjoint by construction. The
  cosine A-vs-D AUC is therefore ~0.0 as a matter of dataset definition, not
  as an empirical finding, and it is NOT evidence that cosine fails in the
  wild. It is the definition of the stress test. The min-entailment AUC is a
  genuine measurement: nothing about how the dataset was built constrains what
  an NLI model scores. The summary restates this next to the numbers.

Signal: min(p_entail(A->B), p_entail(B->A)), computed by agsc_nli.nli_scores_batch
- byte-identical to AGSC-NLI's stage-2 score in agsc_cli_v2.py.

Usage:
  python generate_dataset/nli_separability.py
  python generate_dataset/nli_separability.py --recompute
  python generate_dataset/nli_separability.py --declarative
  python generate_dataset/nli_separability.py --nli-model minilm

Outputs (in generate_dataset/results/):
  nli_separability_scores.csv              per-pair, all 800 pairs, all 4 cats
                                           pair_id, category, query_a, query_b,
                                           cosine, p_entail_ab, p_entail_ba,
                                           min_entail. In --declarative mode
                                           query_a/query_b stay the ORIGINAL
                                           dataset text and query_a_scored /
                                           query_b_scored carry the rewritten
                                           text NLI actually saw.
  fig_cosine_vs_nli_separability.{pdf,png} two-panel cosine | min-entailment
  nli_separability_summary.txt             the printed summary, saved
With --declarative every filename gains a _declarative suffix so both coexist.
"""
import os
import re
import sys
import glob
import argparse

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import agsc_nli as nli          # shared NLI module — never reimplement here
except ImportError as e:
    sys.exit(f"ERROR: cannot import agsc_nli from {HERE}: {e}\n"
             f"       nli_separability.py must live next to agsc_nli.py.")

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    sys.exit("ERROR: scikit-learn is required (roc_auc_score). pip install scikit-learn")

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("ERROR: tqdm is required for the progress bar. pip install tqdm")

DATASET_DIR = os.path.join(HERE, "datasets", "dataset_4")
RESULTS_DIR = os.path.join(HERE, "results")

# Column auto-detection — candidates, not hardcoded assumptions.
CAT_CANDIDATES    = ["category", "cat", "class", "bucket", "group"]
QA_CANDIDATES     = ["query_a", "question_a", "q1", "query1", "sentence1", "text_a"]
QB_CANDIDATES     = ["query_b", "question_b", "q2", "query2", "sentence2", "text_b"]
COSINE_CANDIDATES = ["cosine_similarity", "cosine", "cos_sim", "similarity",
                     "embedding_similarity", "cos"]

POS_CAT, NEG_CAT = "A", "D"     # A = same intent, D = intent flip
N_BINS = 30


# ═══════════════════════════════════════════════════════════════════════════
# LOAD + INSPECT
# ═══════════════════════════════════════════════════════════════════════════

def _detect(columns, candidates, role, required=True):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        sys.exit(f"ERROR: could not auto-detect the '{role}' column.\n"
                 f"       columns present : {list(columns)}\n"
                 f"       looked for      : {candidates}")
    return None


def load_dataset4():
    """
    Load dataset_4 and report its real schema before touching it. Handles both
    the per-category layout (cat_A.csv .. cat_D.csv, which is what this repo
    has) and a single merged CSV, without assuming column names up front.
    """
    if not os.path.isdir(DATASET_DIR):
        merged = DATASET_DIR + ".csv"
        if not os.path.isfile(merged):
            sys.exit(f"ERROR: dataset_4 not found.\n"
                     f"       looked for directory : {DATASET_DIR}\n"
                     f"       looked for file      : {merged}")
        files = [merged]
    else:
        files = sorted(glob.glob(os.path.join(DATASET_DIR, "*.csv")))
        if not files:
            sys.exit(f"ERROR: no CSV files inside {DATASET_DIR}")

    print("=" * 78)
    print("DATASET INSPECTION  (schema is detected, not assumed)")
    print("=" * 78)

    frames = []
    for f in files:
        d = pd.read_csv(f)
        print(f"  {os.path.relpath(f, HERE):<44} {len(d):>4} rows")
        print(f"    columns: {list(d.columns)}")
        frames.append((f, d))

    all_cols = frames[0][1].columns
    col_cat = _detect(all_cols, CAT_CANDIDATES, "category", required=False)
    col_qa  = _detect(all_cols, QA_CANDIDATES, "query_a")
    col_qb  = _detect(all_cols, QB_CANDIDATES, "query_b")
    col_cos = _detect(all_cols, COSINE_CANDIDATES, "precomputed cosine")

    parts = []
    for f, d in frames:
        d = d.copy()
        if col_cat is None or col_cat not in d.columns:
            # fall back to the cat_X.csv filename letter
            stem = os.path.splitext(os.path.basename(f))[0]
            d["_category"] = stem.split("_")[-1].upper()
        else:
            d["_category"] = d[col_cat].astype(str).str.strip().str.upper()
        parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={col_qa: "_qa", col_qb: "_qb", col_cos: "_cosine"})
    df["_cosine"] = pd.to_numeric(df["_cosine"], errors="coerce")

    bad = int(df["_cosine"].isna().sum())
    if bad:
        print(f"  ** WARNING: {bad} rows have a non-numeric cosine and are dropped")
        df = df.dropna(subset=["_cosine"]).reset_index(drop=True)

    df["pair_id"] = np.arange(len(df))

    print()
    print(f"  detected category column : {col_cat or '(none - inferred from filename)'}")
    print(f"  detected query columns   : {col_qa!r}, {col_qb!r}")
    print(f"  detected cosine column   : {col_cos!r}  (used AS-IS, never recomputed)")
    print(f"  total pairs              : {len(df)}")
    print(f"  per category             : {df['_category'].value_counts().sort_index().to_dict()}")
    for cat in sorted(df["_category"].unique()):
        s = df.loc[df["_category"] == cat, "_cosine"]
        print(f"    cat {cat}: cosine {s.min():.3f} .. {s.max():.3f}")

    for cat in (POS_CAT, NEG_CAT):
        if cat not in set(df["_category"]):
            sys.exit(f"ERROR: category {cat} not present; found "
                     f"{sorted(set(df['_category']))}. A-vs-D is the headline figure.")
    print()
    return df


def cosine_bands_are_disjoint(df):
    """
    True if Cat A and Cat D cosine ranges do not overlap — i.e. the categories
    were constructed by cosine band, which makes the cosine AUC definitional
    rather than empirical. Detected, not assumed, so the caveat auto-corrects
    if the dataset is ever rebuilt.
    """
    a = df.loc[df["_category"] == POS_CAT, "_cosine"]
    d = df.loc[df["_category"] == NEG_CAT, "_cosine"]
    return bool(a.max() < d.min() or d.max() < a.min())


# ═══════════════════════════════════════════════════════════════════════════
# DECLARATIVE CONFOUND CONTROL
# ═══════════════════════════════════════════════════════════════════════════
# NLI checkpoints are trained on declarative premise/hypothesis pairs. If our
# queries are interrogative, a null result might be an out-of-distribution
# artifact rather than a real property of entailment. --declarative strips the
# question wrapper so the figure can be produced both ways and compared.

# (pattern, needs_a_subject_prefix) — ordered, first match wins.
_Q_WRAPPERS = [
    (r"^how\s+(?:do|can|could|would|should|might)\s+(?:i|we|you)\s+", True),
    (r"^how\s+to\s+", True),
    (r"^how\s+do\s+", True),
    (r"^what(?:'s|s| is| are)\s+the\s+(?:process|procedure|steps?|way|method)\s+"
     r"(?:for|to|of)\s+", True),
    (r"^what(?:'s|s| is| are)\s+the\s+(?:best\s+)?way\s+to\s+", True),
    (r"^(?:can|could|would|will)\s+(?:i|we|you)\s+(?:please\s+)?", True),
    (r"^(?:please\s+)?(?:help\s+me\s+)?to\s+", True),
    (r"^i\s+(?:want|need|would like)\s+to\s+", True),
    (r"^where\s+(?:can|do)\s+i\s+", True),
    (r"^what(?:'s|s| is| are)\s+", False),
]


def to_declarative(text):
    """
    Best-effort interrogative -> declarative rewrite.
    Returns (rewritten, changed: bool). Deliberately conservative: if no
    wrapper matches, only the trailing '?' is dropped. Coverage is reported so
    the reader can judge how much of the corpus this actually touched.
    """
    original = str(text).strip()
    s = original
    changed = False

    for pattern, needs_subject in _Q_WRAPPERS:
        m = re.match(pattern, s, flags=re.IGNORECASE)
        if m:
            rest = s[m.end():].strip()
            if not rest:
                break
            s = ("I want to " + rest) if needs_subject else rest
            changed = True
            break

    s = s.rstrip("?").strip()
    if s and not s.endswith("."):
        s += "."
    if not s:
        return original, False
    changed = changed or (s.rstrip(".") != original.rstrip("?").strip())
    return s, changed


# ═══════════════════════════════════════════════════════════════════════════
# SCORING (delegated to agsc_nli)
# ═══════════════════════════════════════════════════════════════════════════

def score_pairs(df, model_name, declarative, batch_size=32, chunk=64):
    """
    Score every pair with the SAME bidirectional signal AGSC-NLI stage 2 uses.
    Chunked purely so tqdm can report progress; the NLI work itself is
    agsc_nli.nli_scores_batch.
    """
    # Originals are kept verbatim so the output CSV always carries the dataset
    # text; in --declarative mode the rewritten text NLI actually saw is
    # emitted alongside it rather than replacing it.
    qa_raw = df["_qa"].astype(str).tolist()
    qb_raw = df["_qb"].astype(str).tolist()
    qa_scored, qb_scored = qa_raw, qb_raw

    n_changed = 0
    if declarative:
        qa2, qb2 = [], []
        for a, b in zip(qa_raw, qb_raw):
            ra, ca = to_declarative(a)
            rb, cb = to_declarative(b)
            qa2.append(ra)
            qb2.append(rb)
            n_changed += int(ca or cb)
        print(f"  --declarative: rewrote at least one side of {n_changed}/{len(qa_raw)} "
              f"pairs ({n_changed/max(len(qa_raw),1)*100:.1f}%)")
        print(f"    example: {qa_raw[0]!r}")
        print(f"          -> {qa2[0]!r}")
        qa_scored, qb_scored = qa2, qb2

    pairs = list(zip(qa_scored, qb_scored))
    rows = []
    with tqdm(total=len(pairs), desc="NLI scoring", unit="pair") as bar:
        for i in range(0, len(pairs), chunk):
            part = pairs[i:i + chunk]
            rows.extend(nli.nli_scores_batch(part, model_name, batch_size=batch_size))
            bar.update(len(part))

    out = pd.DataFrame({
        "pair_id":     df["pair_id"].values,
        "category":    df["_category"].values,
        "query_a":     qa_raw,
        "query_b":     qb_raw,
        "cosine":      df["_cosine"].values,
        "p_entail_ab": [r["p_entail_ab"] for r in rows],
        "p_entail_ba": [r["p_entail_ba"] for r in rows],
    })
    if declarative:
        # What the NLI model actually received, for auditing the rewrite.
        out["query_a_scored"] = qa_scored
        out["query_b_scored"] = qb_scored

    # The AGSC-NLI stage-2 signal.
    out["min_entail"] = out[["p_entail_ab", "p_entail_ba"]].min(axis=1)
    out.attrs["declarative_rewrites"] = n_changed
    return out


def output_columns(declarative):
    """Column order for the scores CSV."""
    cols = ["pair_id", "category", "query_a", "query_b",
            "cosine", "p_entail_ab", "p_entail_ba", "min_entail"]
    if declarative:
        cols[4:4] = ["query_a_scored", "query_b_scored"]
    return cols


def load_or_score(df, model_name, declarative, scores_path, recompute):
    if os.path.isfile(scores_path) and not recompute:
        cached = pd.read_csv(scores_path)
        needed = output_columns(declarative)
        missing = [c for c in needed if c not in cached.columns]
        if len(cached) != len(df):
            print(f"  ** cache has {len(cached)} rows but dataset has {len(df)} - rescoring")
        elif missing:
            print(f"  ** cache is missing column(s) {missing} - rescoring")
        else:
            print(f"  using cached scores: {os.path.relpath(scores_path, HERE)}")
            print(f"  (pass --recompute to rescore)")
            return cached
    return score_pairs(df, model_name, declarative)


# ═══════════════════════════════════════════════════════════════════════════
# SEPARABILITY STATISTICS
# ═══════════════════════════════════════════════════════════════════════════

def overlap_coefficient(x_a, x_d, bins):
    """
    Histogram overlap (intersection) of two distributions on shared bins:
    sum over bins of min(p_A, p_D), each histogram normalised to sum 1.
    1.0 = identical distributions, 0.0 = disjoint.
    """
    ha, _ = np.histogram(x_a, bins=bins)
    hd, _ = np.histogram(x_d, bins=bins)
    pa = ha / ha.sum() if ha.sum() else ha.astype(float)
    pd_ = hd / hd.sum() if hd.sum() else hd.astype(float)
    return float(np.minimum(pa, pd_).sum())


def best_balanced_threshold(x_a, x_d):
    """
    Sweep thresholds for the rule "predict Cat A (cache-worthy) if score >= t",
    the same orientation the AUC uses. Returns the balanced-accuracy-optimal
    point and its confusion.

    d_accepted : Cat D pairs scoring >= t — intent flips that still get served
                 from cache. These are the false positives that matter.
    a_rejected : Cat A pairs scoring < t — genuine paraphrases we lose.
    """
    cand = np.unique(np.concatenate([x_a, x_d]))
    if len(cand) > 1:
        mids = (cand[:-1] + cand[1:]) / 2.0
        cand = np.concatenate([[cand[0] - 1e-9], mids, [cand[-1] + 1e-9]])

    best = None
    for t in cand:
        tpr = float((x_a >= t).mean())      # Cat A correctly accepted
        tnr = float((x_d < t).mean())       # Cat D correctly rejected
        bal = (tpr + tnr) / 2.0
        if best is None or bal > best["balanced_acc"]:
            best = {
                "threshold": float(t),
                "balanced_acc": bal,
                "a_recall": tpr,
                "d_rejection_rate": tnr,
                "a_rejected": int((x_a < t).sum()),
                "a_total": int(len(x_a)),
                "d_accepted": int((x_d >= t).sum()),
                "d_total": int(len(x_d)),
            }
    return best


def analyse_signal(name, x_a, x_d, bins):
    y = np.concatenate([np.ones(len(x_a)), np.zeros(len(x_d))])   # 1 = Cat A
    s = np.concatenate([x_a, x_d])
    auc = float(roc_auc_score(y, s))

    a_median = float(np.median(x_a))
    return {
        "name": name,
        "a_mean": float(np.mean(x_a)), "a_median": a_median, "a_std": float(np.std(x_a, ddof=1)),
        "d_mean": float(np.mean(x_d)), "d_median": float(np.median(x_d)),
        "d_std": float(np.std(x_d, ddof=1)),
        "auc": auc,
        "d_above_a_median_pct": float((x_d > a_median).mean() * 100.0),
        "overlap": overlap_coefficient(x_a, x_d, bins),
        "best": best_balanced_threshold(x_a, x_d),
    }


def interpret_auc(auc):
    if auc < 0.45:
        return "INVERSION - Cat D scores HIGHER than Cat A; the signal is anti-correlated with intent equivalence"
    if auc < 0.60:
        return "no separation - the signal is close to uninformative for A vs D"
    if auc < 0.75:
        return "weak separation - some signal, far from a clean threshold"
    if auc < 0.90:
        return "moderate separation"
    return "strong separation"


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE
# ═══════════════════════════════════════════════════════════════════════════

C_A, C_D = "#2563EB", "#DC2626"


def make_figure(scores, out_base, declarative, nli_model_id):
    a = scores[scores["category"] == POS_CAT]
    d = scores[scores["category"] == NEG_CAT]

    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    })

    # IEEE two-column: each panel ~3.4in wide.
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7))

    panels = [
        (axes[0], "cosine", "cosine", "(a) embedding cosine"),
        (axes[1], "min_entail", "NLI min-entailment", "(b) NLI min-entailment"),
    ]

    for ax, col, xlabel, title in panels:
        lo = float(min(a[col].min(), d[col].min()))
        hi = float(max(a[col].max(), d[col].max()))
        pad = (hi - lo) * 0.02 or 0.01
        bins = np.linspace(lo - pad, hi + pad, N_BINS + 1)

        # Identical treatment in both panels so the comparison is honest.
        ax.hist(a[col], bins=bins, color=C_A, alpha=0.55,
                label=f"Cat A - same intent (n={len(a)})", edgecolor="none")
        ax.hist(d[col], bins=bins, color=C_D, alpha=0.55,
                label=f"Cat D - intent flip (n={len(d)})", edgecolor="none")

        # Headroom so the mean labels and the legend never overlap the bars.
        ax.set_ylim(0, ax.get_ylim()[1] * 1.55)

        ax.axvline(a[col].mean(), color=C_A, linestyle="--", linewidth=1.3)
        ax.axvline(d[col].mean(), color=C_D, linestyle="--", linewidth=1.3)
        # Staggered vertically: the two means can sit close together on the
        # x-axis (panel b has them 0.19 apart), so same-height labels collide.
        ax.annotate(f"A mean {a[col].mean():.3f}", xy=(a[col].mean(), 0.995),
                    xycoords=("data", "axes fraction"), ha="center", va="top",
                    fontsize=6.0, color=C_A)
        ax.annotate(f"D mean {d[col].mean():.3f}", xy=(d[col].mean(), 0.925),
                    xycoords=("data", "axes fraction"), ha="center", va="top",
                    fontsize=6.0, color=C_D)

        y = np.concatenate([np.ones(len(a)), np.zeros(len(d))])
        s = np.concatenate([a[col].values, d[col].values])
        auc = roc_auc_score(y, s)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
        ax.set_title(f"{title}\nAUC(A vs D) = {auc:.3f}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.86), frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)

    mode = "declarative rewrite" if declarative else "raw queries"
    fig.suptitle(f"Cat A vs Cat D separability - cosine and NLI entailment "
                 f"({mode}; {nli_model_id})", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.99))

    written = []
    for ext in ("pdf", "png"):
        path = f"{out_base}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

PREDICTION = (
    "PREDICTED: min-entailment AUC (A vs D) <= ~0.65; substantial Cat D mass above\n"
    "           the Cat A median; no threshold gives clean separation\n"
    "           -> NLI inherits the cosine inversion."
)


def build_summary(cos_stats, nli_stats, scores, declarative, nli_model_id,
                  bands_disjoint, n_rewrites):
    L = []
    w = L.append
    bar = "=" * 78

    w(bar)
    w("NLI SEPARABILITY — Cat A (same intent) vs Cat D (intent flip), dataset_4")
    w(bar)
    w(f"  NLI model      : {nli_model_id}")
    w(f"  mode           : {'declarative rewrite' if declarative else 'raw queries (as collected)'}")
    if declarative:
        w(f"  rewrites       : {n_rewrites} pairs had >=1 side rewritten")
    w(f"  n Cat A        : {int((scores['category'] == POS_CAT).sum())}")
    w(f"  n Cat D        : {int((scores['category'] == NEG_CAT).sum())}")
    w(f"  n scored total : {len(scores)}  (all categories, for reuse)")
    w("")
    w(f"  signal         : min(p_entail(A->B), p_entail(B->A))  [AGSC-NLI stage 2]")
    w(f"  cosine         : precomputed text-embedding-3-small, used as-is")
    w("")

    for st in (cos_stats, nli_stats):
        w("-" * 78)
        w(f"  {st['name']}")
        w("-" * 78)
        w(f"    Cat A   mean={st['a_mean']:.4f}  median={st['a_median']:.4f}  std={st['a_std']:.4f}")
        w(f"    Cat D   mean={st['d_mean']:.4f}  median={st['d_median']:.4f}  std={st['d_std']:.4f}")
        w(f"    delta (A - D) of means : {st['a_mean'] - st['d_mean']:+.4f}")
        w("")
        w(f"    ROC-AUC (predict A vs D) : {st['auc']:.4f}")
        w(f"      -> {interpret_auc(st['auc'])}")
        w(f"    histogram overlap coeff  : {st['overlap']:.4f}   (1.0 = identical, 0.0 = disjoint)")
        w(f"    Cat D above Cat A median : {st['d_above_a_median_pct']:.1f}%  "
          f"(Cat D masquerading as strong paraphrase)")
        w("")
        b = st["best"]
        w(f"    best balanced-accuracy threshold : {b['threshold']:.4f}")
        w(f"      balanced accuracy   : {b['balanced_acc']:.4f}")
        w(f"      Cat A recall        : {b['a_recall']:.4f}   "
          f"({b['a_rejected']}/{b['a_total']} genuine paraphrases wrongly REJECTED)")
        w(f"      Cat D rejection     : {b['d_rejection_rate']:.4f}   "
          f"({b['d_accepted']}/{b['d_total']} intent flips still ACCEPTED)")
        w("")

    # ── central claim check ────────────────────────────────────────────────
    w(bar)
    w("[CENTRAL CLAIM CHECK]")
    w(bar)
    for line in PREDICTION.splitlines():
        w("  " + line)
    w("")
    w(f"  ACTUAL:")
    w(f"    cosine         AUC(A vs D) = {cos_stats['auc']:.4f}   "
      f"overlap = {cos_stats['overlap']:.4f}")
    w(f"    min-entailment AUC(A vs D) = {nli_stats['auc']:.4f}   "
      f"overlap = {nli_stats['overlap']:.4f}")
    w(f"    Cat D above Cat A median : cosine {cos_stats['d_above_a_median_pct']:.1f}%  "
      f"| NLI {nli_stats['d_above_a_median_pct']:.1f}%")
    w(f"    best balanced acc        : cosine {cos_stats['best']['balanced_acc']:.4f}  "
      f"| NLI {nli_stats['best']['balanced_acc']:.4f}")
    w("")

    auc = nli_stats["auc"]
    nb = nli_stats["best"]
    claim_holds = (auc <= 0.65) or (nb["balanced_acc"] < 0.80)

    if auc < 0.45:
        verdict = ("VERDICT: CLAIM HOLDS (strong form) - min-entailment is INVERTED for A vs D "
                   f"(AUC {auc:.3f} < 0.5). Cat D intent flips score HIGHER on entailment than "
                   "Cat A paraphrases. The cosine inversion reproduces in NLI space.")
    elif auc <= 0.65:
        verdict = ("VERDICT: CLAIM HOLDS - min-entailment barely separates A from D "
                   f"(AUC {auc:.3f}), and the best threshold still leaves "
                   f"{nb['d_accepted']}/{nb['d_total']} intent flips accepted and "
                   f"{nb['a_rejected']}/{nb['a_total']} paraphrases rejected. NLI is a proxy for "
                   "the wrong quantity, same as cosine.")
    elif nb["balanced_acc"] < 0.80:
        verdict = ("VERDICT: CLAIM PARTIALLY HOLDS - min-entailment carries real signal "
                   f"(AUC {auc:.3f}, above the predicted <=0.65) but no threshold is clean: "
                   f"the optimum still accepts {nb['d_accepted']}/{nb['d_total']} intent flips "
                   f"and rejects {nb['a_rejected']}/{nb['a_total']} paraphrases. Report this as "
                   "a partial win for NLI, not as an inversion.")
    else:
        verdict = ("VERDICT: CLAIM FAILS - min-entailment SEPARATES Cat A from Cat D "
                   f"(AUC {auc:.3f}, balanced acc {nb['balanced_acc']:.3f} at "
                   f"threshold {nb['threshold']:.3f}). NLI does NOT inherit the cosine "
                   "inversion. The paper needs the partial-win story, not the "
                   "'wrong quantity' story.")
    w("  " + verdict)
    w(f"  (claim_holds={claim_holds})")
    w("")

    # ── caveats ────────────────────────────────────────────────────────────
    w(bar)
    w("CAVEATS - read before quoting any number above")
    w(bar)
    if bands_disjoint:
        w("  1. THE COSINE AUC IS DEFINITIONAL, NOT EMPIRICAL. dataset_4's Cat A and")
        w("     Cat D cosine ranges are disjoint by construction (A caps below where D")
        w("     begins), because the categories were DEFINED by cosine band. The cosine")
        w("     AUC of ~0.0 is therefore the definition of this stress test, not a")
        w("     finding about cosine in the wild, and it must not be reported as one.")
        w("     Only the NLI AUC is a free measurement here: nothing about how the")
        w("     dataset was built constrains what an NLI model scores.")
    else:
        w("  1. Cat A and Cat D cosine ranges OVERLAP in this dataset, so the cosine")
        w("     AUC is a genuine measurement rather than a construction artifact.")
    w("  2. Cat D is adversarial by design (high-cosine intent flips), so these")
    w("     numbers are a worst case, not a production hit-rate estimate.")
    if not declarative:
        w(f"  3. {nli.OOD_NOTE}.")
        w("     Re-run with --declarative to check whether the interrogative form is")
        w("     confounding the result.")
    else:
        w("  3. Declarative mode is a best-effort regex rewrite, not a parser. Compare")
        w("     against the raw run; a large gap means the rewrite, not entailment, is")
        w("     doing the work.")
    w("  4. Pair counts are per-category and fixed; no confidence intervals are")
    w("     computed here. Bootstrap before putting an AUC in a table.")
    w("")
    return "\n".join(L)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Measure whether NLI min-entailment separates Cat A from Cat D "
                    "on dataset_4, or inherits the cosine inversion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--nli-model", dest="nli_model", default=nli.DEFAULT_NLI_MODEL,
                   help=f"NLI cross-encoder, alias or HF id (default: {nli.DEFAULT_NLI_MODEL})")
    p.add_argument("--declarative", action="store_true",
                   help="strip interrogative wrappers before NLI scoring (confound control); "
                        "writes *_declarative.* outputs. Never touches the cosine column.")
    p.add_argument("--recompute", action="store_true",
                   help="ignore the cached scores CSV and rescore all pairs")
    p.add_argument("--batch-size", type=int, default=32, help="NLI batch size (default: 32)")
    args = p.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = "_declarative" if args.declarative else ""
    scores_path  = os.path.join(RESULTS_DIR, f"nli_separability_scores{suffix}.csv")
    summary_path = os.path.join(RESULTS_DIR, f"nli_separability_summary{suffix}.txt")
    fig_base     = os.path.join(RESULTS_DIR, f"fig_cosine_vs_nli_separability{suffix}")

    df = load_dataset4()
    bands_disjoint = cosine_bands_are_disjoint(df)

    nli_model_id = nli.resolve_model_name(args.nli_model)
    print("=" * 78)
    print("[CENTRAL CLAIM CHECK] prediction stated BEFORE computing")
    print("=" * 78)
    for line in PREDICTION.splitlines():
        print("  " + line)
    print()
    print(f"  NLI model : {nli_model_id}")
    print(f"  mode      : {'declarative rewrite' if args.declarative else 'raw queries'}")
    print()

    scores = load_or_score(df, args.nli_model, args.declarative, scores_path, args.recompute)
    n_rewrites = scores.attrs.get("declarative_rewrites", 0)

    scores[output_columns(args.declarative)].to_csv(scores_path, index=False)
    print(f"\n  wrote {os.path.relpath(scores_path, HERE)}  ({len(scores)} rows)")

    a = scores[scores["category"] == POS_CAT]
    d = scores[scores["category"] == NEG_CAT]

    cos_bins = np.linspace(min(a["cosine"].min(), d["cosine"].min()),
                           max(a["cosine"].max(), d["cosine"].max()), N_BINS + 1)
    nli_bins = np.linspace(min(a["min_entail"].min(), d["min_entail"].min()),
                           max(a["min_entail"].max(), d["min_entail"].max()), N_BINS + 1)

    cos_stats = analyse_signal("COSINE (text-embedding-3-small, precomputed)",
                               a["cosine"].values, d["cosine"].values, cos_bins)
    nli_stats = analyse_signal("MIN-ENTAILMENT (bidirectional NLI, AGSC-NLI stage 2)",
                               a["min_entail"].values, d["min_entail"].values, nli_bins)

    summary = build_summary(cos_stats, nli_stats, scores, args.declarative,
                            nli_model_id, bands_disjoint, n_rewrites)
    print()
    print(summary)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)

    figs = make_figure(scores, fig_base, args.declarative, nli_model_id)

    print("=" * 78)
    print("FILES WRITTEN")
    print("=" * 78)
    for path in [scores_path, summary_path, *figs]:
        print(f"  {path}   ({os.path.getsize(path):,} bytes)")
    print()


if __name__ == "__main__":
    main()
