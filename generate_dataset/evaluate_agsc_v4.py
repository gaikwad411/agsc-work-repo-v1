"""
AGSC Evaluation v4 — updated with KeyBERT support
- Supports extractor argument: yake (default) or keybert
- Uses precomputed cosine_similarity from CSV (no OpenAI embeddings API needed)
- Fixes single-class confusion matrix for Cat A (all True) and Cat C (all False)
- YAKE: pure Python, no PyTorch required
- KeyBERT: requires pip install keybert sentence-transformers torch (CPU-only)
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# ── YAKE ─────────────────────────────────────────────────────────────────────
try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False
    print("YAKE not installed. Run: pip install yake")

# ── KeyBERT ───────────────────────────────────────────────────────────────────
try:
    from keybert import KeyBERT
    KEYBERT_AVAILABLE = True
except ImportError:
    KEYBERT_AVAILABLE = False
    print("KeyBERT not installed. Run: pip install keybert sentence-transformers")
    print("Falling back to YAKE or simple extraction.")

# ── SentenceTransformer for anchor embedding similarity ───────────────────────
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

# ── Initialise extractors once (expensive to reload per query) ────────────────
_yake     = yake.KeywordExtractor(top=5, stopwords=None) if YAKE_AVAILABLE else None
_kw_model = KeyBERT(model="all-MiniLM-L6-v2") if KEYBERT_AVAILABLE else None

# Load ST model independently — newer KeyBERT versions wrap .model in
# SentenceTransformerBackend which does not expose .encode() directly.
_st_model = SentenceTransformer("all-MiniLM-L6-v2") if ST_AVAILABLE else None


# ═══════════════════════════════════════════════════════════════════════════
# ANCHOR EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def extract_anchors_keybert(text, top_n=3):
    """
    KeyBERT: selects keyphrases whose embeddings are most similar
    to the full query embedding. Bridges lexical gaps — e.g. recognises
    that 'password' and 'credentials' are semantically close.
    Requires: keybert, sentence-transformers, torch (CPU-only is fine).
    """
    if not _kw_model:
        return set()
    kws = _kw_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 2),
        stop_words="english",
        top_n=top_n
    )
    return set(kw.lower() for kw, _ in kws)


def extract_anchors_yake(text, top_n=3):
    """
    YAKE: statistical keyword extraction using term position,
    frequency, and co-occurrence. Pure Python, no torch needed.
    Fast (<5ms per query) but lexical — cannot bridge vocabulary gaps.
    """
    if not _yake:
        return set()
    kws = _yake.extract_keywords(text)
    return set(kw.lower() for kw, _ in kws[:top_n])


def extract_anchors_simple(text, top_n=5):
    """
    Fallback: broad stopword removal, pick longest tokens.
    Used when neither YAKE nor KeyBERT is available.
    """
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
        "tell","give","let","help","please","try","sure","okay","yes","no",
        "hi","hello","thanks","thank","sorry","okay","ok","hey","dear"
    }
    words = re.findall(r'\b[a-z][a-z0-9+#._-]*\b', text.lower())
    anchors = [w for w in words if w not in stopwords and len(w) > 2]
    return set(sorted(set(anchors), key=len, reverse=True)[:top_n])


def get_anchors(text, method="yake"):
    """
    Route to the requested extractor with fallback chain:
      keybert -> simple (if KeyBERT unavailable)
      yake    -> simple (if YAKE unavailable or returns empty)
      simple  -> simple always
    """
    if method == "keybert":
        if KEYBERT_AVAILABLE:
            anchors = extract_anchors_keybert(text)
            return anchors if anchors else extract_anchors_simple(text)
        else:
            print("  WARNING: KeyBERT not available, falling back to simple extraction.")
            return extract_anchors_simple(text)
    elif method == "yake":
        if YAKE_AVAILABLE:
            anchors = extract_anchors_yake(text)
            return anchors if anchors else extract_anchors_simple(text)
        else:
            return extract_anchors_simple(text)
    else:
        return extract_anchors_simple(text)


# ═══════════════════════════════════════════════════════════════════════════
# ANCHOR SIMILARITY — two modes depending on extractor
# ═══════════════════════════════════════════════════════════════════════════

def jaccard_overlap(set_a, set_b):
    """
    Set intersection over union.
    Correct for YAKE: anchors are lexical tokens, exact match makes sense.
    NOT suitable for KeyBERT: anchors may be semantically equivalent
    but share no string tokens (e.g. 'password' vs 'credentials').
    """
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def anchor_embedding_similarity(set_a, set_b):
    """
    Cosine similarity between mean embeddings of two anchor sets.
    Used for KeyBERT mode — recognises semantic equivalence between
    anchor terms even when they share no exact string tokens.
    Example: {'password','reset'} vs {'credentials','login'} -> ~0.55
    Falls back to Jaccard if ST model unavailable.
    """
    if not _st_model or not set_a or not set_b:
        return jaccard_overlap(set_a, set_b)

    try:
        emb_a = _st_model.encode(list(set_a), convert_to_numpy=True).mean(axis=0)
        emb_b = _st_model.encode(list(set_b), convert_to_numpy=True).mean(axis=0)
        cos = float(np.dot(emb_a, emb_b) /
                    (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
        # Normalise to [0, 1] — cosine can be slightly negative for dissimilar terms
        return max(0.0, cos)
    except Exception:
        return jaccard_overlap(set_a, set_b)


def compute_anchor_similarity(set_a, set_b, method="yake"):
    """
    Route to the correct anchor comparison function:
      yake    -> Jaccard overlap (lexical, fast)
      keybert -> anchor embedding cosine similarity (semantic, bridges vocab gaps)
    """
    if method == "keybert":
        return anchor_embedding_similarity(set_a, set_b)
    return jaccard_overlap(set_a, set_b)


# ═══════════════════════════════════════════════════════════════════════════
# DECISION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def gptcache_decision(cosine_score, threshold=0.7):
    """
    Baseline GPTCache: hit if cosine similarity >= threshold.
    Uses precomputed cosine from CSV — no API call.
    """
    return int(cosine_score >= threshold)


def agsc_decision(query_a, query_b, cosine_score,
                  tau_a=0.0, alpha=0.5, tau_h=0.5,
                  extractor="yake"):
    """
    AGSC two-stage pipeline:

    Stage 1 — Anchor pre-filter:
      Extract anchors using selected extractor (yake or keybert).
      Compute Jaccard overlap. If overlap < tau_a -> reject (cache miss).

    Stage 2 — Combined score:
      combined = alpha * overlap + (1 - alpha) * cosine
      If combined >= tau_h -> cache hit, else miss.

    Parameters:
      tau_a     : anchor pre-filter threshold (0.0 = disabled)
      alpha     : anchor weight in combined score (0.5 = equal weight)
      tau_h     : final hit threshold for combined score
      extractor : 'yake' or 'keybert'

    Returns: (hit: int, overlap: float, combined: float)
    """
    anchors_a = get_anchors(query_a, method=extractor)
    anchors_b = get_anchors(query_b, method=extractor)

    # YAKE: Jaccard (lexical set overlap)
    # KeyBERT: anchor embedding cosine similarity (semantic — bridges vocab gaps)
    overlap = compute_anchor_similarity(anchors_a, anchors_b, method=extractor)

    # Stage 1: pre-filter gate
    if overlap < tau_a:
        return 0, overlap, 0.0

    # Stage 2: combined score
    combined = alpha * overlap + (1 - alpha) * cosine_score
    return int(combined >= tau_h), overlap, combined


# ═══════════════════════════════════════════════════════════════════════════
# METRICS — handles single-class categories (Cat A = all True, Cat C = all False)
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, label):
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

    p_s = f"{prec:.3f}"   if not np.isnan(prec)   else "n/a"
    r_s = f"{recall:.3f}" if not np.isnan(recall) else "n/a"
    f_s = f"{f1:.3f}"     if not np.isnan(f1)     else "n/a"

    print(f"  [{label:25s}]  "
          f"TP={tp:3d} FP={fp:3d} FN={fn:3d} TN={tn:3d}  "
          f"P={p_s}  R={r_s}  F1={f_s}")

    return {
        "label": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": round(prec, 4)   if not np.isnan(prec)   else None,
        "recall":    round(recall, 4) if not np.isnan(recall) else None,
        "f1":        round(f1, 4)     if not np.isnan(f1)     else None,
    }


# ═══════════════════════════════════════════════════════════════════════════
# PROCESS ONE CATEGORY FILE
# ═══════════════════════════════════════════════════════════════════════════

def process_file(file_path, extractor="yake", tau_a=0.0, alpha=0.5,
                 baseline_threshold=0.7, tau_h=0.5):

    df = pd.read_csv(file_path)
    print(f"  {len(df)} rows")

    required = {"query_a", "query_b", "intent_equivalent", "cosine_similarity"}
    missing  = required - set(df.columns)
    if missing:
        print(f"  ERROR — missing columns: {missing}")
        return pd.DataFrame()

    records = []
    for i, row in df.iterrows():
        qa    = str(row["query_a"])
        qb    = str(row["query_b"])
        truth = int(bool(row["intent_equivalent"]))
        cos   = float(row["cosine_similarity"])
        cat   = str(row.get("category", "?"))

        base_hit = gptcache_decision(cos, threshold=baseline_threshold)

        agsc_hit, overlap, combined = agsc_decision(
            qa, qb, cos,
            tau_a=tau_a, alpha=alpha, tau_h=tau_h,
            extractor=extractor
        )

        records.append({
            "query_a":        qa,
            "query_b":        qb,
            "category":       cat,
            "ground_truth":   truth,
            "cosine_sim":     round(cos, 4),
            "anchor_overlap": round(overlap, 4),
            "combined_score": round(combined, 4),
            "baseline_hit":   base_hit,
            "agsc_hit":       agsc_hit,
            "anchors_a":      str(get_anchors(qa, method=extractor)),
            "anchors_b":      str(get_anchors(qb, method=extractor)),
        })

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def run_evaluation(dataset_name, extractor="yake", tau_a=0.0, alpha=0.5,
                   baseline_threshold=0.7, tau_h=0.5):

    dataset_path = os.path.join("datasets", dataset_name)
    timestamp    = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir  = os.path.join("results", f"{dataset_name}_{extractor}_v4_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    all_records  = []
    summary_rows = []

    for cat in ["A", "B", "C", "D"]:
        path = os.path.join(dataset_path, f"cat_{cat}.csv")
        if not os.path.exists(path):
            print(f"\nCat {cat} — not found, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"Category {cat}")
        print(f"{'='*60}")

        df = process_file(path, extractor=extractor, tau_a=tau_a, alpha=alpha,
                          baseline_threshold=baseline_threshold, tau_h=tau_h)
        if df.empty:
            continue

        df.to_csv(os.path.join(results_dir, f"cat_{cat}_detail.csv"), index=False)
        all_records.append(df)

        m_b = compute_metrics(df["ground_truth"], df["baseline_hit"],
                              f"GPTCache Cat-{cat}")
        m_a = compute_metrics(df["ground_truth"], df["agsc_hit"],
                              f"AGSC     Cat-{cat}")
        summary_rows.append({**m_b, "category": cat, "system": "GPTCache"})
        summary_rows.append({**m_a, "category": cat, "system": "AGSC"})

    if not all_records:
        print("\nNo data processed. Check dataset folder path.")
        return

    df_all = pd.concat(all_records, ignore_index=True)
    df_all.to_csv(os.path.join(results_dir, "all_results.csv"), index=False)

    print(f"\n{'='*60}")
    print("OVERALL — all categories combined")
    print(f"{'='*60}")
    compute_metrics(df_all["ground_truth"], df_all["baseline_hit"],
                    "GPTCache Overall")
    compute_metrics(df_all["ground_truth"], df_all["agsc_hit"],
                    "AGSC     Overall")

    print(f"\n{'='*60}")
    print("RESULTS FOR YOUR PAPER")
    print(f"{'='*60}")

    callouts = [
        ("D", "Cat D  False positive reduction  <- AGSC should win here"),
        ("A", "Cat A  False negative reduction  <- AGSC should win here"),
        ("B", "Cat B  Sanity check              <- both should be high"),
        ("C", "Cat C  Sanity check              <- both should miss"),
    ]

    for cat, label in callouts:
        sub = df_all[df_all["category"] == cat]
        if sub.empty:
            continue
        print(f"\n{label}")
        print(f"  n={len(sub)}")
        print(f"  avg cosine similarity : {sub['cosine_sim'].mean():.3f}")
        print(f"  avg anchor overlap    : {sub['anchor_overlap'].mean():.3f}")
        print(f"  GPTCache hits         : {sub['baseline_hit'].sum()} / {len(sub)}")
        print(f"  AGSC hits             : {sub['agsc_hit'].sum()} / {len(sub)}")
        if cat == "D":
            reduction = sub["baseline_hit"].sum() - sub["agsc_hit"].sum()
            print(f"  False positives blocked by AGSC: {reduction}")
        if cat == "A":
            recovery = sub["agsc_hit"].sum() - sub["baseline_hit"].sum()
            print(f"  False negatives recovered by AGSC: {recovery}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print(f"\n{'='*60}")
    print(f"Saved to      : {results_dir}")
    print(f"Extractor     : {extractor}")
    print(f"tau_a         : {tau_a}  (anchor pre-filter threshold)")
    print(f"alpha         : {alpha}  (anchor weight in combined score)")
    print(f"tau_h         : {tau_h}  (final hit threshold)")
    print(f"baseline_t    : {baseline_threshold}  (GPTCache cosine threshold)")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_agsc_v4.py <dataset_name> [extractor] [tau_a] [alpha] [tau_h]")
        print("Example: python evaluate_agsc_v4.py dataset_1 keybert 0.0 0.5 0.5")
        print("         python evaluate_agsc_v4.py dataset_1 yake 0.0 0.5 0.5")
        sys.exit(1)

    # Second argument is extractor name if it is a word, otherwise default to yake
    extractor  = "yake"
    arg_offset = 0
    if len(sys.argv) > 2 and sys.argv[2].lower() in ("keybert", "yake", "simple"):
        extractor  = sys.argv[2].lower()
        arg_offset = 1

    run_evaluation(
        dataset_name       = sys.argv[1],
        extractor          = extractor,
        tau_a              = float(sys.argv[2 + arg_offset]) if len(sys.argv) > 2 + arg_offset else 0.0,
        alpha              = float(sys.argv[3 + arg_offset]) if len(sys.argv) > 3 + arg_offset else 0.5,
        baseline_threshold = 0.7,
        tau_h              = float(sys.argv[4 + arg_offset]) if len(sys.argv) > 4 + arg_offset else 0.5,
    )