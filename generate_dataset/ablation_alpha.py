"""
AGSC Alpha Ablation Study
Sweeps alpha from 0.0 to 1.0 for both YAKE and KeyBERT extractors.
Saves per-run detail CSVs and a single consolidated summary CSV for the paper.

Usage:
    python ablation_alpha.py dataset_4
    python ablation_alpha.py dataset_4 --tau_h 0.5 --tau_a 0.0
"""

import pandas as pd
import numpy as np
import os
import sys
import argparse
from datetime import datetime

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False
    print("YAKE not installed. Run: pip install yake")

try:
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    KEYBERT_AVAILABLE = True
except ImportError:
    KEYBERT_AVAILABLE = False
    print("KeyBERT not installed. Run: pip install keybert sentence-transformers")

# ── Initialise models once ────────────────────────────────────────────────────
_yake     = yake.KeywordExtractor(top=5, stopwords=None) if YAKE_AVAILABLE else None
_kw_model = KeyBERT(model="all-MiniLM-L6-v2") if KEYBERT_AVAILABLE else None
_st_model = SentenceTransformer("all-MiniLM-L6-v2") if KEYBERT_AVAILABLE else None


# ═══════════════════════════════════════════════════════════════════════════
# ANCHOR EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def extract_anchors_yake(text, top_n=3):
    if not _yake:
        return set()
    kws = _yake.extract_keywords(text)
    return set(kw.lower() for kw, _ in kws[:top_n])


def extract_anchors_keybert(text, top_n=3):
    if not _kw_model:
        return set()
    kws = _kw_model.extract_keywords(
        text, keyphrase_ngram_range=(1, 2),
        stop_words="english", top_n=top_n
    )
    return set(kw.lower() for kw, _ in kws)


def extract_anchors_simple(text, top_n=5):
    import re
    stopwords = {
        "the","is","are","was","were","be","been","a","an","of","to","in",
        "for","on","with","at","by","from","how","what","why","when","where",
        "who","which","do","does","did","can","could","would","should","will",
        "may","might","i","my","me","we","our","you","your","it","its","this",
        "that","and","or","but","if","not","no","so","they","them","there",
        "their","he","she","his","her","had","has","have","get","set","need",
        "want","know","find","see","look","just","also","more","any","all",
        "some","very","much","well","still","never","always","about","into",
        "than","then","here","other","same","own","out","even","back","down",
        "after","before","up","right","way","time","new","old","good","best",
        "first","last","long","make","use","go","come","take","put","show",
        "tell","give","let","help","please","try","sure","okay","yes","no"
    }
    words = re.findall(r'\b[a-z][a-z0-9+#._-]*\b', text.lower())
    anchors = [w for w in words if w not in stopwords and len(w) > 2]
    return set(sorted(set(anchors), key=len, reverse=True)[:top_n])


def get_anchors(text, method="yake"):
    if method == "keybert":
        if KEYBERT_AVAILABLE:
            a = extract_anchors_keybert(text)
            return a if a else extract_anchors_simple(text)
        return extract_anchors_simple(text)
    elif method == "yake":
        if YAKE_AVAILABLE:
            a = extract_anchors_yake(text)
            return a if a else extract_anchors_simple(text)
        return extract_anchors_simple(text)
    return extract_anchors_simple(text)


# ═══════════════════════════════════════════════════════════════════════════
# SIMILARITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def jaccard_overlap(set_a, set_b):
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def anchor_embedding_similarity(set_a, set_b):
    if not _st_model or not set_a or not set_b:
        return jaccard_overlap(set_a, set_b)
    try:
        ea = _st_model.encode(list(set_a), convert_to_numpy=True).mean(axis=0)
        eb = _st_model.encode(list(set_b), convert_to_numpy=True).mean(axis=0)
        return float(max(0.0, np.dot(ea, eb) /
                         (np.linalg.norm(ea) * np.linalg.norm(eb))))
    except Exception:
        return jaccard_overlap(set_a, set_b)


def compute_anchor_similarity(set_a, set_b, method="yake"):
    if method == "keybert":
        return anchor_embedding_similarity(set_a, set_b)
    return jaccard_overlap(set_a, set_b)


# ═══════════════════════════════════════════════════════════════════════════
# METRICS (no sklearn dependency)
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    prec   = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1     = (2 * prec * recall / (prec + recall)
              if not (np.isnan(prec) or np.isnan(recall) or (prec + recall) == 0)
              else float("nan"))
    return tp, fp, fn, tn, prec, recall, f1


# ═══════════════════════════════════════════════════════════════════════════
# LOAD AND PRE-COMPUTE ANCHORS (do this once per extractor, not per alpha)
# ═══════════════════════════════════════════════════════════════════════════

def load_category(file_path, extractor):
    """
    Load CSV and pre-compute anchor sets and overlap for every pair.
    Anchor extraction is independent of alpha — doing it once per
    category saves significant time during the sweep.
    """
    df = pd.read_csv(file_path)
    rows = []
    for _, row in df.iterrows():
        qa    = str(row["query_a"])
        qb    = str(row["query_b"])
        truth = int(bool(row["intent_equivalent"]))
        cos   = float(row["cosine_similarity"])
        cat   = str(row.get("category", "?"))

        anchors_a = get_anchors(qa, method=extractor)
        anchors_b = get_anchors(qb, method=extractor)
        overlap   = compute_anchor_similarity(anchors_a, anchors_b,
                                              method=extractor)
        rows.append({
            "query_a":  qa,
            "query_b":  qb,
            "category": cat,
            "truth":    truth,
            "cos":      cos,
            "overlap":  overlap,
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE ALPHA RUN (uses precomputed overlaps)
# ═══════════════════════════════════════════════════════════════════════════

def run_alpha(df_all, alpha, tau_h, baseline_threshold=0.7):
    """
    Given precomputed overlaps and cosine values, apply alpha and
    compute metrics for GPTCache and AGSC at this alpha value.
    Returns one summary row per category plus overall.
    """
    rows = []

    categories = sorted(df_all["category"].unique())
    for cat in categories:
        sub = df_all[df_all["category"] == cat].copy()

        base_pred = (sub["cos"] >= baseline_threshold).astype(int)
        combined  = alpha * sub["overlap"] + (1 - alpha) * sub["cos"]
        agsc_pred = (combined >= tau_h).astype(int)

        tp_b, fp_b, fn_b, tn_b, p_b, r_b, f1_b = compute_metrics(
            sub["truth"], base_pred)
        tp_a, fp_a, fn_a, tn_a, p_a, r_a, f1_a = compute_metrics(
            sub["truth"], agsc_pred)

        rows.append({
            "alpha": alpha, "tau_h": tau_h, "category": cat,
            "n": len(sub),
            "avg_cosine":  round(sub["cos"].mean(), 4),
            "avg_overlap": round(sub["overlap"].mean(), 4),
            # GPTCache
            "base_TP": tp_b, "base_FP": fp_b,
            "base_FN": fn_b, "base_TN": tn_b,
            "base_P":  round(p_b, 4)  if not np.isnan(p_b)  else None,
            "base_R":  round(r_b, 4)  if not np.isnan(r_b)  else None,
            "base_F1": round(f1_b, 4) if not np.isnan(f1_b) else None,
            # AGSC
            "agsc_TP": tp_a, "agsc_FP": fp_a,
            "agsc_FN": fn_a, "agsc_TN": tn_a,
            "agsc_P":  round(p_a, 4)  if not np.isnan(p_a)  else None,
            "agsc_R":  round(r_a, 4)  if not np.isnan(r_a)  else None,
            "agsc_F1": round(f1_a, 4) if not np.isnan(f1_a) else None,
            "agsc_hits": int(agsc_pred.sum()),
        })

    # Overall
    base_pred_all = (df_all["cos"] >= baseline_threshold).astype(int)
    combined_all  = alpha * df_all["overlap"] + (1 - alpha) * df_all["cos"]
    agsc_pred_all = (combined_all >= tau_h).astype(int)

    tp_b, fp_b, fn_b, tn_b, p_b, r_b, f1_b = compute_metrics(
        df_all["truth"], base_pred_all)
    tp_a, fp_a, fn_a, tn_a, p_a, r_a, f1_a = compute_metrics(
        df_all["truth"], agsc_pred_all)

    rows.append({
        "alpha": alpha, "tau_h": tau_h, "category": "OVERALL",
        "n": len(df_all),
        "avg_cosine":  round(df_all["cos"].mean(), 4),
        "avg_overlap": round(df_all["overlap"].mean(), 4),
        "base_TP": tp_b, "base_FP": fp_b,
        "base_FN": fn_b, "base_TN": tn_b,
        "base_P":  round(p_b, 4)  if not np.isnan(p_b)  else None,
        "base_R":  round(r_b, 4)  if not np.isnan(r_b)  else None,
        "base_F1": round(f1_b, 4) if not np.isnan(f1_b) else None,
        "agsc_TP": tp_a, "agsc_FP": fp_a,
        "agsc_FN": fn_a, "agsc_TN": tn_a,
        "agsc_P":  round(p_a, 4)  if not np.isnan(p_a)  else None,
        "agsc_R":  round(r_a, 4)  if not np.isnan(r_a)  else None,
        "agsc_F1": round(f1_a, 4) if not np.isnan(f1_a) else None,
        "agsc_hits": int(agsc_pred_all.sum()),
    })

    return rows


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ABLATION
# ═══════════════════════════════════════════════════════════════════════════

def run_ablation(dataset_name, extractor, tau_h=0.5, tau_a=0.0,
                 baseline_threshold=0.7):

    ALPHA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    dataset_path = os.path.join("datasets", dataset_name)
    timestamp    = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir  = os.path.join(
        "results", f"ablation_alpha_{dataset_name}_{extractor}_{timestamp}"
    )
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Alpha ablation — {extractor.upper()} — {dataset_name}")
    print(f"tau_h={tau_h}  tau_a={tau_a}  baseline_t={baseline_threshold}")
    print(f"{'='*60}")

    # ── Step 1: load all categories and pre-compute anchors ───────────────
    print(f"\nPre-computing {extractor} anchor overlaps (done once)...")
    all_dfs = []
    for cat in ["A", "B", "C", "D"]:
        path = os.path.join(dataset_path, f"cat_{cat}.csv")
        if not os.path.exists(path):
            print(f"  Cat {cat} not found, skipping")
            continue
        print(f"  Cat {cat}...", end=" ", flush=True)
        df_cat = load_category(path, extractor)
        all_dfs.append(df_cat)
        print(f"{len(df_cat)} rows, avg_overlap={df_cat['overlap'].mean():.3f}")

    if not all_dfs:
        print("No data found. Check dataset path.")
        return

    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal pairs: {len(df_all)}")

    # ── Step 2: sweep alpha ───────────────────────────────────────────────
    print(f"\nSweeping alpha: {ALPHA_VALUES}")
    print(f"{'Alpha':>6}  {'AGSC_P':>7}  {'AGSC_R':>7}  {'AGSC_F1':>8}  "
          f"{'CatA_hits':>10}  {'CatD_FP':>8}  {'CatB_F1':>8}")
    print("-" * 70)

    all_rows = []

    for alpha in ALPHA_VALUES:
        rows = run_alpha(df_all, alpha, tau_h, baseline_threshold)
        all_rows.extend(rows)

        # Print one-line summary for overall row
        overall = [r for r in rows if r["category"] == "OVERALL"][0]
        cat_a   = [r for r in rows if r["category"] == "A"]
        cat_b   = [r for r in rows if r["category"] == "B"]
        cat_d   = [r for r in rows if r["category"] == "D"]

        a_hits = cat_a[0]["agsc_hits"] if cat_a else "-"
        d_fp   = cat_d[0]["agsc_FP"]  if cat_d else "-"
        b_f1   = cat_b[0]["agsc_F1"]  if cat_b else "-"

        p  = f"{overall['agsc_P']:.3f}"  if overall["agsc_P"]  is not None else " n/a"
        r  = f"{overall['agsc_R']:.3f}"  if overall["agsc_R"]  is not None else " n/a"
        f1 = f"{overall['agsc_F1']:.3f}" if overall["agsc_F1"] is not None else " n/a"

        print(f"  {alpha:>4}  {p:>7}  {r:>7}  {f1:>8}  "
              f"{str(a_hits):>10}  {str(d_fp):>8}  {str(b_f1):>8}")

    # ── Step 3: save results ──────────────────────────────────────────────
    df_results = pd.DataFrame(all_rows)
    full_path  = os.path.join(results_dir, "ablation_full.csv")
    df_results.to_csv(full_path, index=False)

    # Paper-ready summary: OVERALL rows only, key columns
    df_overall = df_results[df_results["category"] == "OVERALL"][[
        "alpha", "agsc_P", "agsc_R", "agsc_F1",
        "base_P", "base_R", "base_F1"
    ]].copy()
    df_overall.columns = [
        "alpha",
        "AGSC_Precision", "AGSC_Recall", "AGSC_F1",
        "GPTCache_Precision", "GPTCache_Recall", "GPTCache_F1"
    ]
    overall_path = os.path.join(results_dir, "ablation_overall_summary.csv")
    df_overall.to_csv(overall_path, index=False)

    # Paper-ready summary: Cat D FP and Cat A hits by alpha
    cat_d_rows = df_results[df_results["category"] == "D"][[
        "alpha", "agsc_FP", "base_FP", "avg_overlap"
    ]].copy()
    cat_d_rows.columns = ["alpha", "AGSC_FP", "GPTCache_FP", "avg_overlap"]

    cat_a_rows = df_results[df_results["category"] == "A"][[
        "alpha", "agsc_hits", "agsc_F1", "avg_overlap"
    ]].copy()
    cat_a_rows.columns = ["alpha", "AGSC_hits", "AGSC_F1", "avg_overlap"]

    cat_d_path = os.path.join(results_dir, "ablation_catD_summary.csv")
    cat_a_path = os.path.join(results_dir, "ablation_catA_summary.csv")
    cat_d_rows.to_csv(cat_d_path, index=False)
    cat_a_rows.to_csv(cat_a_path, index=False)

    print(f"\n{'='*60}")
    print(f"Results saved to: {results_dir}")
    print(f"  ablation_full.csv          — all categories, all alpha values")
    print(f"  ablation_overall_summary.csv — overall P/R/F1 by alpha (for paper)")
    print(f"  ablation_catD_summary.csv   — Cat D FP reduction by alpha")
    print(f"  ablation_catA_summary.csv   — Cat A recovery by alpha")
    print(f"{'='*60}")

    # ── Step 4: identify optimal alpha ───────────────────────────────────
    df_opt = df_results[df_results["category"] == "OVERALL"].copy()
    df_opt = df_opt.dropna(subset=["agsc_F1"])
    if not df_opt.empty:
        best = df_opt.loc[df_opt["agsc_F1"].idxmax()]
        print(f"\nOptimal alpha by F1: {best['alpha']}"
              f"  →  P={best['agsc_P']:.3f}"
              f"  R={best['agsc_R']:.3f}"
              f"  F1={best['agsc_F1']:.3f}")

    return results_dir


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AGSC alpha ablation study"
    )
    parser.add_argument("dataset_name",
                        help="Dataset folder name e.g. dataset_4")
    parser.add_argument("--extractor", default="both",
                        choices=["yake", "keybert", "both"],
                        help="Extractor to use (default: both)")
    parser.add_argument("--tau_h", type=float, default=0.5,
                        help="Hit threshold (default: 0.5)")
    parser.add_argument("--tau_a", type=float, default=0.0,
                        help="Anchor pre-filter threshold (default: 0.0)")
    args = parser.parse_args()

    extractors = (["yake", "keybert"] if args.extractor == "both"
                  else [args.extractor])

    for ext in extractors:
        if ext == "keybert" and not KEYBERT_AVAILABLE:
            print(f"\nSkipping KeyBERT — not installed.")
            continue
        if ext == "yake" and not YAKE_AVAILABLE:
            print(f"\nSkipping YAKE — not installed.")
            continue
        run_ablation(
            dataset_name       = args.dataset_name,
            extractor          = ext,
            tau_h              = args.tau_h,
            tau_a              = args.tau_a,
            baseline_threshold = 0.7
        )
