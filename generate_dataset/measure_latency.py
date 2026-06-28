"""
AGSC Latency Measurement
Measures per-query latency for YAKE and KeyBERT anchor extraction.
Saves detailed CSV reports for the paper.

Usage:
    python measure_latency.py
    python measure_latency.py --runs 100
    python measure_latency.py --runs 200 --output_dir results/latency
"""

import time
import argparse
import os
import numpy as np
import pandas as pd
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


# ═══════════════════════════════════════════════════════════════════════════
# TEST QUERIES — diverse domains matching your dataset
# ═══════════════════════════════════════════════════════════════════════════

TEST_QUERIES = [
    # Customer service
    "How to reset my password?",
    "What is the refund policy for damaged products?",
    "Can I cancel my subscription before the billing date?",
    "How do I track my order status?",
    "What are the available payment methods?",
    # Banking
    "How do I block my lost credit card?",
    "What is the minimum balance requirement for a savings account?",
    "How do I dispute a transaction on my credit card?",
    "What documents are needed for a personal loan application?",
    "How do I update my registered mobile number in bank records?",
    # Health
    "What are the common symptoms of diabetes?",
    "How do I book a home lab test?",
    "What is the recommended dosage for paracetamol for adults?",
    "How do I find a specialist doctor near my location?",
    "What are the side effects of long-term antibiotic use?",
    # Technology
    "How do I fix a slow internet connection at home?",
    "What is the difference between 4G and 5G networks?",
    "How do I recover deleted photos from my Android phone?",
    "How do I transfer data from my old phone to a new phone?",
    "How do I clear cache on an Android device?",
    # Government and travel
    "How do I apply for a passport in India?",
    "What documents are required for a USA visa application?",
    "How do I link my Aadhaar card with PAN card online?",
    "What is the last date to file income tax return this year?",
    "How do I register a new vehicle at the RTO?",
    # Finance
    "What are the best mutual funds to invest in for beginners?",
    "How does a fixed deposit work and what are the interest rates?",
    "What is the difference between term insurance and life insurance?",
    "How do I check and improve my CIBIL credit score?",
    "How does UPI payment work and how do I set it up?",
]


# ═══════════════════════════════════════════════════════════════════════════
# WARMUP — important for accurate timing
# ═══════════════════════════════════════════════════════════════════════════

def warmup_yake(extractor, n=5):
    """Run a few queries through YAKE to warm up JIT and caches."""
    for q in TEST_QUERIES[:n]:
        extractor.extract_keywords(q)


def warmup_keybert(kw_model, n=3):
    """Run a few queries through KeyBERT to load model into memory."""
    for q in TEST_QUERIES[:n]:
        kw_model.extract_keywords(q, keyphrase_ngram_range=(1,2),
                                  stop_words="english", top_n=3)


def warmup_anchor_emb(st_model, n=3):
    """Warm up sentence transformer encoding."""
    for q in TEST_QUERIES[:n]:
        st_model.encode([q], convert_to_numpy=True)


# ═══════════════════════════════════════════════════════════════════════════
# TIMING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def time_function(func, queries, runs_per_query=1):
    """
    Time a function across all queries, runs_per_query times each.
    Returns list of per-query latencies in milliseconds.
    """
    latencies = []
    for q in queries:
        for _ in range(runs_per_query):
            start = time.perf_counter()
            func(q)
            end   = time.perf_counter()
            latencies.append((end - start) * 1000)
    return latencies


def summarise(latencies, label):
    arr = np.array(latencies)
    return {
        "method":   label,
        "n_queries": len(arr),
        "mean_ms":  round(float(arr.mean()), 3),
        "std_ms":   round(float(arr.std()), 3),
        "min_ms":   round(float(arr.min()), 3),
        "p25_ms":   round(float(np.percentile(arr, 25)), 3),
        "median_ms":round(float(np.median(arr)), 3),
        "p75_ms":   round(float(np.percentile(arr, 75)), 3),
        "p95_ms":   round(float(np.percentile(arr, 95)), 3),
        "max_ms":   round(float(arr.max()), 3),
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN MEASUREMENT
# ═══════════════════════════════════════════════════════════════════════════

def run_latency_measurement(runs=100, output_dir="results/latency"):

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Repeat TEST_QUERIES to reach requested run count
    queries = (TEST_QUERIES * ((runs // len(TEST_QUERIES)) + 1))[:runs]

    print(f"\n{'='*60}")
    print(f"AGSC Latency Measurement")
    print(f"Queries per method : {runs}")
    print(f"Output dir         : {output_dir}")
    print(f"{'='*60}\n")

    results_summary = []
    results_detail  = []

    # ── YAKE ─────────────────────────────────────────────────────────────
    if YAKE_AVAILABLE:
        print("Initialising YAKE...", end=" ", flush=True)
        ye = yake.KeywordExtractor(top=5, stopwords=None)
        print("done")

        print("Warming up YAKE (5 queries)...", end=" ", flush=True)
        warmup_yake(ye)
        print("done")

        print(f"Timing YAKE over {runs} queries...", end=" ", flush=True)
        def yake_fn(q):
            return ye.extract_keywords(q)

        yake_lats = time_function(yake_fn, queries)
        print("done")

        summary = summarise(yake_lats, "YAKE")
        results_summary.append(summary)

        for i, (q, lat) in enumerate(zip(queries, yake_lats)):
            results_detail.append({
                "method": "YAKE", "query_idx": i,
                "query": q, "latency_ms": round(lat, 4)
            })

        print(f"  YAKE mean: {summary['mean_ms']:.2f}ms  "
              f"median: {summary['median_ms']:.2f}ms  "
              f"p95: {summary['p95_ms']:.2f}ms")
    else:
        print("YAKE not available — skipping")

    print()

    # ── KeyBERT ──────────────────────────────────────────────────────────
    if KEYBERT_AVAILABLE:
        print("Initialising KeyBERT...", end=" ", flush=True)
        kw = KeyBERT(model="all-MiniLM-L6-v2")
        st = SentenceTransformer("all-MiniLM-L6-v2")
        print("done")

        print("Warming up KeyBERT (3 queries)...", end=" ", flush=True)
        warmup_keybert(kw)
        print("done")

        # KeyBERT extraction only
        print(f"Timing KeyBERT extraction over {runs} queries...",
              end=" ", flush=True)
        def keybert_fn(q):
            return kw.extract_keywords(q, keyphrase_ngram_range=(1, 2),
                                       stop_words="english", top_n=3)

        kb_lats = time_function(keybert_fn, queries)
        print("done")

        summary_kb = summarise(kb_lats, "KeyBERT")
        results_summary.append(summary_kb)

        for i, (q, lat) in enumerate(zip(queries, kb_lats)):
            results_detail.append({
                "method": "KeyBERT", "query_idx": i,
                "query": q, "latency_ms": round(lat, 4)
            })

        print(f"  KeyBERT mean: {summary_kb['mean_ms']:.2f}ms  "
              f"median: {summary_kb['median_ms']:.2f}ms  "
              f"p95: {summary_kb['p95_ms']:.2f}ms")

        print()

        # Anchor embedding similarity (the extra step in KeyBERT mode)
        print("Warming up anchor embedding similarity...",
              end=" ", flush=True)
        warmup_anchor_emb(st)
        print("done")

        print(f"Timing anchor embedding similarity over {runs} queries...",
              end=" ", flush=True)

        def anchor_emb_fn(q):
            """Simulate full AGSC KeyBERT pipeline per query pair."""
            anchors = set(k for k, _ in kw.extract_keywords(
                q, keyphrase_ngram_range=(1,2),
                stop_words="english", top_n=3))
            if anchors:
                st.encode(list(anchors), convert_to_numpy=True).mean(axis=0)

        emb_lats = time_function(anchor_emb_fn, queries)
        print("done")

        summary_emb = summarise(emb_lats, "KeyBERT+AnchorEmbSim")
        results_summary.append(summary_emb)

        for i, (q, lat) in enumerate(zip(queries, emb_lats)):
            results_detail.append({
                "method": "KeyBERT+AnchorEmbSim", "query_idx": i,
                "query": q, "latency_ms": round(lat, 4)
            })

        print(f"  KeyBERT+AnchorEmbSim mean: {summary_emb['mean_ms']:.2f}ms  "
              f"median: {summary_emb['median_ms']:.2f}ms  "
              f"p95: {summary_emb['p95_ms']:.2f}ms")
    else:
        print("KeyBERT not available — skipping")

    # ── LLM reference point ───────────────────────────────────────────────
    results_summary.append({
        "method":    "LLM call (GPT-4o reference)",
        "n_queries": "-",
        "mean_ms":   "2000–5000",
        "std_ms":    "-",
        "min_ms":    "~600 TTFT",
        "p25_ms":    "-",
        "median_ms": "~3000",
        "p75_ms":    "-",
        "p95_ms":    "~5000",
        "max_ms":    "-",
    })

    # ── Save results ──────────────────────────────────────────────────────
    df_summary = pd.DataFrame(results_summary)
    df_detail  = pd.DataFrame(results_detail)

    summary_path = os.path.join(output_dir,
                                f"latency_summary_{timestamp}.csv")
    detail_path  = os.path.join(output_dir,
                                f"latency_detail_{timestamp}.csv")

    df_summary.to_csv(summary_path, index=False)
    df_detail.to_csv(detail_path,   index=False)

    # ── Print paper-ready table ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print("LATENCY SUMMARY — for your paper")
    print(f"{'='*60}")
    print(f"{'Method':<28} {'Mean':>8} {'Median':>8} {'P95':>8} {'vs LLM':>12}")
    print("-" * 68)

    llm_ref = 3000
    for row in results_summary:
        if row["method"] == "LLM call (GPT-4o reference)":
            print(f"{'LLM call (GPT-4o)':<28} {'2000–5000':>8} {'~3000':>8} {'~5000':>8} {'baseline':>12}")
        else:
            mean = float(row["mean_ms"])
            med  = float(row["median_ms"])
            p95  = float(row["p95_ms"])
            speedup = llm_ref / mean
            print(f"{row['method']:<28} {mean:>7.1f}ms {med:>7.1f}ms "
                  f"{p95:>7.1f}ms {speedup:>10.0f}x faster")

    print(f"\n{'='*60}")
    print(f"Saved to:")
    print(f"  {summary_path}")
    print(f"  {detail_path}")
    print(f"{'='*60}")

    return summary_path, detail_path


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure AGSC anchor extraction latency"
    )
    parser.add_argument(
        "--runs", type=int, default=100,
        help="Number of queries to time per method (default: 100)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/latency",
        help="Directory to save results (default: results/latency)"
    )
    args = parser.parse_args()

    run_latency_measurement(runs=args.runs, output_dir=args.output_dir)
