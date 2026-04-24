"""
AGSC Evaluation — Corrected Implementation
Compares: GPTCache baseline vs AGSC (KeyBERT anchors + Jaccard pre-filter + embedding re-rank)
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics import (precision_score, recall_score,
                             f1_score, confusion_matrix)

# ── Optional: use KeyBERT if installed, else fall back to YAKE ──────────────
try:
    from keybert import KeyBERT
    KEYBERT_AVAILABLE = True
except ImportError:
    KEYBERT_AVAILABLE = False
    print("KeyBERT not found — using YAKE only. Install: pip install keybert")

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False
    print("YAKE not found — Install: pip install yake")

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Models (initialise once) ─────────────────────────────────────────────────
kw_model = KeyBERT(model="all-MiniLM-L6-v2") if KEYBERT_AVAILABLE else None
yake_extractor = yake.KeywordExtractor(top=5, stopwords=None) if YAKE_AVAILABLE else None


# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDING
# ═══════════════════════════════════════════════════════════════════════════

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(response.data[0].embedding)


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ═══════════════════════════════════════════════════════════════════════════
# ANCHOR EXTRACTION  (this is what was missing in your original code)
# ═══════════════════════════════════════════════════════════════════════════

def extract_anchors_keybert(text, top_n=3):
    """KeyBERT: picks keyphrases whose embedding is closest to full query."""
    if not kw_model:
        return set()
    keywords = kw_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 2),
        stop_words="english",
        top_n=top_n
    )
    return set(kw.lower() for kw, _ in keywords)


def extract_anchors_yake(text, top_n=3):
    """YAKE: statistical extractor — fast, no model inference needed."""
    if not yake_extractor:
        return set()
    keywords = yake_extractor.extract_keywords(text)
    return set(kw.lower() for kw, _ in keywords[:top_n])


def extract_anchors_simple(text, top_n=5):
    """
    Fallback if neither KeyBERT nor YAKE installed.
    Removes a broad stopword list — better than your original version.
    """
    import re
    stopwords = {
        "the","is","are","was","were","be","been","being",
        "a","an","of","to","in","for","on","with","at","by",
        "from","up","about","into","through","during",
        "how","what","why","when","where","who","which","do",
        "does","did","can","could","would","should","will","may",
        "might","shall","must","i","my","me","we","our","you",
        "your","it","its","this","that","these","those","and",
        "or","but","if","not","no","so","than","then","there",
        "their","they","them","he","she","his","her","had",
        "has","have","make","use","using","used","get","set",
        "let","give","need","want","know","find","show","tell",
        "go","come","take","put","see","look","just","also",
        "more","like","very","such","some","any","all","both",
        "each","between","same","different","other"
    }
    words = re.findall(r'\b[a-z][a-z0-9+#._-]*\b', text.lower())
    anchors = [w for w in words if w not in stopwords and len(w) > 2]
    # return top_n longest words — longer = more likely to be technical terms
    anchors_sorted = sorted(set(anchors), key=len, reverse=True)
    return set(anchors_sorted[:top_n])


def get_anchors(text, method="keybert"):
    if method == "keybert":
        anchors = extract_anchors_keybert(text)
        if not anchors:
            anchors = extract_anchors_simple(text)
        return anchors
    elif method == "yake":
        anchors = extract_anchors_yake(text)
        if not anchors:
            anchors = extract_anchors_simple(text)
        return anchors
    else:
        return extract_anchors_simple(text)


# ═══════════════════════════════════════════════════════════════════════════
# JACCARD OVERLAP  (the core AGSC pre-filter signal)
# ═══════════════════════════════════════════════════════════════════════════

def jaccard_overlap(set_a, set_b):
    """
    Intersection over Union of two anchor sets.
    Returns 0.0 if both sets are empty to avoid division by zero.
    """
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# ═══════════════════════════════════════════════════════════════════════════
# DECISION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def gptcache_decision(emb_a, emb_b, threshold=0.7):
    """
    Baseline: pure cosine similarity on full embeddings.
    Returns (hit: bool, score: float)
    """
    score = cosine_sim(emb_a, emb_b)
    return score >= threshold, score


def agsc_decision(query_a, query_b, emb_a, emb_b,
                  tau_a=0.2,    # anchor overlap threshold for pre-filter
                  alpha=0.5,    # anchor weight in combined score
                  tau_h=0.6,    # final hit threshold
                  extractor="keybert"):
    """
    AGSC two-stage pipeline:
      Stage 1 — anchor pre-filter: if Jaccard overlap < tau_a → reject immediately
      Stage 2 — embedding re-rank: combined score = alpha*overlap + (1-alpha)*cosine
    Returns (hit: bool, overlap: float, cosine: float, combined: float)
    """
    # Stage 1: extract anchors and compute overlap
    anchors_a = get_anchors(query_a, method=extractor)
    anchors_b = get_anchors(query_b, method=extractor)
    overlap = jaccard_overlap(anchors_a, anchors_b)

    # Pre-filter gate
    if overlap < tau_a:
        return False, overlap, cosine_sim(emb_a, emb_b), 0.0

    # Stage 2: compute combined score
    cos = cosine_sim(emb_a, emb_b)
    combined = alpha * overlap + (1 - alpha) * cos
    return combined >= tau_h, overlap, cos, combined


# PROCESS ONE CSV FILE

def process_file(file_path, extractor="keybert",
                 tau_a=0.2, alpha=0.5,
                 baseline_threshold=0.7, agsc_tau_h=0.6):

    df = pd.read_csv(file_path)
    records = []

    for _, row in df.iterrows():
        qa, qb = str(row["query_a"]), str(row["query_b"])
        truth = bool(row["intent_equivalent"])

        # Compute embeddings once — used by both systems
        emb_a = get_embedding(qa)
        emb_b = get_embedding(qb)

        # ── Baseline (GPTCache) ──────────────────────────────────────────
        baseline_hit, cos_score = gptcache_decision(
            emb_a, emb_b, threshold=baseline_threshold
        )

        # ── AGSC ────────────────────────────────────────────────────────
        agsc_hit, overlap, cos_score2, combined = agsc_decision(
            qa, qb, emb_a, emb_b,
            tau_a=tau_a, alpha=alpha, tau_h=agsc_tau_h,
            extractor=extractor
        )

        records.append({
            "query_a":        qa,
            "query_b":        qb,
            "category":       row.get("category", "?"),
            "ground_truth":   truth,
            "cosine_sim":     round(cos_score, 4),
            "anchor_overlap": round(overlap, 4),
            "combined_score": round(combined, 4),
            "baseline_hit":   baseline_hit,
            "agsc_hit":       agsc_hit,
        })

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(df, pred_col, label):
    """Compute precision, recall, F1 and confusion matrix values."""
    y_true = df["ground_truth"].astype(int).values
    y_pred = df[pred_col].astype(int).values

    # Handle edge cases where all predictions are one class
    if y_pred.sum() == 0 or y_pred.sum() == len(y_pred):
        prec = recall = f1 = float("nan")
        tn = fp = fn = tp = 0
    else:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        prec   = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1     = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n  [{label}]  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"            Precision={prec:.3f}  Recall={recall:.3f}  F1={f1:.3f}")
    return {"label": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": recall, "f1": f1}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def run_evaluation(dataset_name, extractor="keybert",
                   tau_a=0.2, alpha=0.5,
                   baseline_threshold=0.7, agsc_tau_h=0.6):

    dataset_path = os.path.join("datasets", dataset_name)
    timestamp    = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir  = os.path.join("results", f"{dataset_name}_agsc_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    categories     = ["A", "B", "C", "D"]
    all_records    = []
    summary_rows   = []

    for cat in categories:
        file_path = os.path.join(dataset_path, f"cat_{cat}.csv")
        if not os.path.exists(file_path):
            print(f"Skipping {cat} — file not found")
            continue

        print(f"\n{'='*50}")
        print(f"Category {cat}")
        print(f"{'='*50}")

        df_res = process_file(
            file_path, extractor=extractor,
            tau_a=tau_a, alpha=alpha,
            baseline_threshold=baseline_threshold,
            agsc_tau_h=agsc_tau_h
        )
        df_res.to_csv(
            os.path.join(results_dir, f"cat_{cat}_detail.csv"), index=False
        )
        all_records.append(df_res)

        # Per-category metrics
        m_base = compute_metrics(df_res, "baseline_hit", f"GPTCache  Cat-{cat}")
        m_agsc = compute_metrics(df_res, "agsc_hit",     f"AGSC      Cat-{cat}")

        summary_rows.append({**m_base, "category": cat, "system": "GPTCache"})
        summary_rows.append({**m_agsc, "category": cat, "system": "AGSC"})

    # Overall metrics across all categories
    if all_records:
        df_all = pd.concat(all_records, ignore_index=True)
        df_all.to_csv(os.path.join(results_dir, "all_results.csv"), index=False)

        print(f"\n{'='*50}")
        print("OVERALL (all categories combined)")
        print(f"{'='*50}")
        compute_metrics(df_all, "baseline_hit", "GPTCache  Overall")
        compute_metrics(df_all, "agsc_hit",     "AGSC      Overall")

        # Per-category summary printout
        print(f"\n{'='*50}")
        print("PER-CATEGORY SUMMARY")
        print(f"{'='*50}")
        for cat in categories:
            sub = df_all[df_all["category"] == cat]
            if sub.empty:
                continue
            print(f"\nCat {cat} — n={len(sub)}"
                  f"  avg_cosine={sub['cosine_sim'].mean():.3f}"
                  f"  avg_overlap={sub['anchor_overlap'].mean():.3f}")
            compute_metrics(sub, "baseline_hit", f"GPTCache Cat-{cat}")
            compute_metrics(sub, "agsc_hit",     f"AGSC     Cat-{cat}")

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print(f"\nAll results saved in: {results_dir}")
    print(f"\nKey parameters used:")
    print(f"  Extractor         : {extractor}")
    print(f"  Anchor threshold  : tau_a = {tau_a}")
    print(f"  Anchor weight     : alpha = {alpha}")
    print(f"  Hit threshold     : tau_h = {agsc_tau_h}")
    print(f"  Baseline threshold: {baseline_threshold}")


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python evaluate_agsc.py <dataset_name> [extractor] [tau_a] [alpha] [tau_h]")
        print("Example: python evaluate_agsc.py dataset_1 keybert 0.2 0.5 0.6")
        sys.exit(1)

    dataset_name = sys.argv[1]
    extractor    = sys.argv[2] if len(sys.argv) > 2 else "keybert"
    tau_a        = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    alpha        = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    tau_h        = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6

    run_evaluation(
        dataset_name,
        extractor=extractor,
        tau_a=tau_a,
        alpha=alpha,
        baseline_threshold=0.7,
        agsc_tau_h=tau_h
    )
