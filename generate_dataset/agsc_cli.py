"""
AGSC interactive CLI — run the three cache-decision methods on a single
query pair and print what each one decides.

Methods compared:
  1. GPTCache baseline   — cosine >= tau
  2. AGSC-YAKE           — Jaccard anchor overlap,  alpha*overlap + (1-alpha)*cosine >= tau_h
  3. AGSC-KeyBERT        — embedding anchor overlap, same combination rule

Decision logic is NOT reimplemented here — gptcache_decision / agsc_decision /
get_anchors / compute_anchor_similarity are imported from evaluate_agsc_v4.py,
and the default thresholds are read from tuned_operating_points.csv, so this
tool always agrees with the reported results by construction.

Usage:
  python agsc_cli.py "How do I return a damaged product?" \
                     "How do I exchange a damaged product?"

  python agsc_cli.py QA QB --objective min_cat_d_fp_rate
  python agsc_cli.py QA QB --alpha 0.5 --tau-h 0.7 --tau-a 0.2
  python agsc_cli.py QA QB --embedder local --json
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_agsc_v4 as agsc  # noqa: E402  (reused, not reimplemented)

HERE = os.path.dirname(os.path.abspath(__file__))
TUNED_POINTS = os.path.join(HERE, "tuned_operating_points.csv")
EMBED_MODEL = "text-embedding-3-small"   # must match config.yaml dataset.embedding_model


# ═══════════════════════════════════════════════════════════════════════════
# OPERATING POINTS
# ═══════════════════════════════════════════════════════════════════════════

def load_operating_points(objective):
    """
    Pull the tuned (tau | alpha, tau_h, tau_a) for each method from
    tuned_operating_points.csv. Nothing is hardcoded — if the tuner is
    re-run, this CLI follows it automatically.
    """
    if not os.path.exists(TUNED_POINTS):
        sys.exit(f"ERROR: {TUNED_POINTS} not found — run tune_operating_points.py first.")

    df = pd.read_csv(TUNED_POINTS)
    available = sorted(df["objective"].unique())
    if objective not in available:
        sys.exit(f"ERROR: unknown objective '{objective}'. Available: {available}")

    points = {}
    for method in ("gptcache", "agsc_yake", "agsc_keybert"):
        sel = df[(df["method"] == method) & (df["objective"] == objective)]
        if sel.empty:
            sys.exit(f"ERROR: no tuned point for method={method}, objective={objective}")
        r = sel.iloc[0]
        points[method] = {
            "config_id": r["config_id"],
            "tau":   float(r["tau"])   if pd.notna(r["tau"])   else None,
            "alpha": float(r["alpha"]) if pd.notna(r["alpha"]) else None,
            "tau_h": float(r["tau_h"]) if pd.notna(r["tau_h"]) else None,
            "tau_a": float(r["tau_a"]) if pd.notna(r["tau_a"]) else None,
            "test_f1": float(r["test_f1"]),
            "test_cat_d_fp_rate": float(r["test_cat_d_fp_rate"]),
        }
    return points


# ═══════════════════════════════════════════════════════════════════════════
# QUERY-LEVEL COSINE
# ═══════════════════════════════════════════════════════════════════════════

def cosine_openai(qa, qb):
    """
    text-embedding-3-small, the same model used to build dataset_4's
    cosine_similarity column. Needed for the tuned thresholds to mean
    anything. Requires OPENAI_API_KEY (.env is loaded automatically).
    """
    from openai import OpenAI
    from dotenv import load_dotenv

    load_dotenv(os.path.join(HERE, ".env"))
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (checked environment and generate_dataset/.env)")

    client = OpenAI(api_key=key)
    resp = client.embeddings.create(model=EMBED_MODEL, input=[qa, qb])
    a = np.array(resp.data[0].embedding)
    b = np.array(resp.data[1].embedding)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), EMBED_MODEL


def cosine_local(qa, qb):
    """
    Offline fallback: all-MiniLM-L6-v2 (already loaded by evaluate_agsc_v4
    for anchor similarity). NOTE: MiniLM cosine is NOT on the same scale as
    text-embedding-3-small — it runs materially higher for unrelated text —
    so the tuned thresholds are not calibrated for it. Sanity-check use only.
    """
    if agsc._st_model is None:
        raise RuntimeError("sentence-transformers unavailable — cannot use local embedder")
    emb = agsc._st_model.encode([qa, qb], convert_to_numpy=True)
    a, b = emb[0], emb[1]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), "all-MiniLM-L6-v2"


def resolve_cosine(qa, qb, embedder):
    """Returns (cosine, model_name, calibrated: bool, note: str|None)."""
    if embedder == "local":
        cos, model = cosine_local(qa, qb)
        return cos, model, False, "local embedder - tuned thresholds are not calibrated for this scale"

    try:
        cos, model = cosine_openai(qa, qb)
        return cos, model, True, None
    except Exception as e:
        if embedder == "openai":          # explicitly requested — do not silently substitute
            sys.exit(f"ERROR: OpenAI embedding failed: {e}\n"
                     f"       Use --embedder local for an offline (uncalibrated) run.")
        cos, model = cosine_local(qa, qb)
        return cos, model, False, f"fell back to local embedder ({e}) - thresholds not calibrated"


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def run_gptcache(cos, tau):
    hit = agsc.gptcache_decision(cos, threshold=tau)
    return {
        "method": "GPTCache (baseline)",
        "hit": int(hit),
        "cosine": cos,
        "overlap": None,
        "combined": cos,
        "threshold": tau,
        "params": f"tau={tau:g}",
        "anchors_a": None,
        "anchors_b": None,
        "prefiltered": False,
    }


def run_agsc(qa, qb, cos, extractor, alpha, tau_h, tau_a, label):
    # Extracted separately for display; the decision itself comes from the
    # canonical agsc_decision() so this CLI cannot drift from the experiments.
    anchors_a = agsc.get_anchors(qa, method=extractor)
    anchors_b = agsc.get_anchors(qb, method=extractor)

    hit, overlap, combined = agsc.agsc_decision(
        qa, qb, cos, tau_a=tau_a, alpha=alpha, tau_h=tau_h, extractor=extractor
    )
    prefiltered = overlap < tau_a

    return {
        "method": label,
        "hit": int(hit),
        "cosine": cos,
        "overlap": float(overlap),
        "combined": float(combined),
        "threshold": tau_h,
        "params": f"alpha={alpha:g}, tau_h={tau_h:g}, tau_a={tau_a:g}",
        "anchors_a": sorted(anchors_a),
        "anchors_b": sorted(anchors_b),
        "prefiltered": bool(prefiltered),
        "overlap_kind": "jaccard (lexical)" if extractor == "yake" else "embedding cosine (semantic)",
    }


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def verdict(hit):
    return "HIT  (serve from cache)" if hit else "MISS (call the LLM)"


def print_report(qa, qb, cos, model, calibrated, note, results, objective, show_anchors):
    print()
    print("=" * 74)
    print("AGSC CACHE DECISION")
    print("=" * 74)
    print(f"  Query A : {qa}")
    print(f"  Query B : {qb}")
    print()
    print(f"  Embedding model : {model}")
    print(f"  Query cosine    : {cos:.4f}")
    print(f"  Operating point : {objective} (from tuned_operating_points.csv)")
    if not calibrated:
        print(f"  ** WARNING: {note}")
    print()

    print("-" * 74)
    print(f"{'METHOD':<22}{'OVERLAP':>10}{'SCORE':>10}{'THRESH':>9}   DECISION")
    print("-" * 74)
    for r in results:
        ov = "     n/a" if r["overlap"] is None else f"{r['overlap']:8.4f}"
        print(f"{r['method']:<22}{ov:>10}{r['combined']:10.4f}{r['threshold']:9.2f}   {verdict(r['hit'])}")
    print("-" * 74)

    print()
    for r in results:
        print(f"  {r['method']}  [{r['params']}]")
        if r["overlap"] is not None:
            print(f"    overlap metric : {r['overlap_kind']}")
            if show_anchors:
                print(f"    anchors A      : {r['anchors_a']}")
                print(f"    anchors B      : {r['anchors_b']}")
            if r["prefiltered"]:
                print(f"    stage 1        : REJECTED - overlap {r['overlap']:.4f} < tau_a")
            else:
                a, t = r["params"], r["threshold"]
                print(f"    stage 2        : {r['combined']:.4f} "
                      f"{'>=' if r['hit'] else '<'} {t:.2f}  ->  {'HIT' if r['hit'] else 'MISS'}")
        else:
            print(f"    stage 1        : {r['cosine']:.4f} "
                  f"{'>=' if r['hit'] else '<'} {r['threshold']:.2f}  ->  {'HIT' if r['hit'] else 'MISS'}")
        print()

    decisions = {r["hit"] for r in results}
    if len(decisions) == 1:
        print(f"  All three methods agree: {verdict(decisions.pop())}")
    else:
        print("  Methods DISAGREE - see per-method breakdown above.")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Compare GPTCache / AGSC-YAKE / AGSC-KeyBERT cache decisions on one query pair.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='example:\n  python agsc_cli.py "How do I reset my password?" "How can I renew my access code?"',
    )
    p.add_argument("query_a", help="cached query")
    p.add_argument("query_b", help="incoming query")
    p.add_argument("--objective", default="max_f1",
                   help="which tuned operating point to use (default: max_f1)")
    p.add_argument("--embedder", choices=["openai", "local", "auto"], default="auto",
                   help="query embedding backend (default: auto = openai, fall back to local)")
    p.add_argument("--alpha", type=float, help="override anchor weight for both AGSC variants")
    p.add_argument("--tau-h", type=float, dest="tau_h", help="override hit threshold")
    p.add_argument("--tau-a", type=float, dest="tau_a", help="override anchor pre-filter")
    p.add_argument("--tau", type=float, help="override GPTCache cosine threshold")
    p.add_argument("--no-anchors", action="store_true", help="hide extracted anchor sets")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    args = p.parse_args()

    pts = load_operating_points(args.objective)

    def pick(method, key, override):
        return override if override is not None else pts[method][key]

    cos, model, calibrated, note = resolve_cosine(args.query_a, args.query_b, args.embedder)

    results = [
        run_gptcache(cos, pick("gptcache", "tau", args.tau)),
        run_agsc(args.query_a, args.query_b, cos, "yake",
                 pick("agsc_yake", "alpha", args.alpha),
                 pick("agsc_yake", "tau_h", args.tau_h),
                 pick("agsc_yake", "tau_a", args.tau_a),
                 "AGSC-YAKE"),
        run_agsc(args.query_a, args.query_b, cos, "keybert",
                 pick("agsc_keybert", "alpha", args.alpha),
                 pick("agsc_keybert", "tau_h", args.tau_h),
                 pick("agsc_keybert", "tau_a", args.tau_a),
                 "AGSC-KeyBERT"),
    ]

    if args.json:
        print(json.dumps({
            "query_a": args.query_a,
            "query_b": args.query_b,
            "embedding_model": model,
            "cosine": cos,
            "calibrated": calibrated,
            "note": note,
            "objective": args.objective,
            "results": results,
        }, indent=2))
    else:
        print_report(args.query_a, args.query_b, cos, model, calibrated, note,
                     results, args.objective, show_anchors=not args.no_anchors)


if __name__ == "__main__":
    main()
