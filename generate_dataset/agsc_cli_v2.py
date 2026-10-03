"""
AGSC interactive CLI v2 — STAGED cache-decision pipeline with NLI as the
precision gate. Sits alongside agsc_cli.py (v1); v1 is unchanged.

The target failure is Cat D: intent-flip pairs ("return a damaged product" vs
"exchange a damaged product") whose cosine is high, so GPTCache HITs them and
serves the wrong cached answer. v2's answer: cosine RECALLS candidates, NLI
REJECTS the wrong ones.

    Stage 1 — RECALL gate     cosine >= tau      (unchanged from v1)
    Stage 2 — PRECISION gate  min(p_entail(A->B), p_entail(B->A)) >= nli_threshold

Stage 1 uses the SAME tau as the GPTCache baseline, read from
tuned_operating_points.csv, so the comparison is matched at one operating
point. Stage 2 only ever runs on pairs stage 1 admitted — if cosine < tau the
NLI model is never called.

Methods compared:
  1. GPTCache (baseline)   — cosine >= tau
  2. AGSC-KeyBERT (v1)     — embedding anchor overlap, at its tuned point
  3. AGSC-NLI (staged, v2) — cosine gate -> bidirectional NLI gate

Anti-drift: nothing is reimplemented here. resolve_cosine / load_operating_points
come from agsc_cli.py (v1), agsc_decision / gptcache_decision from
evaluate_agsc_v4.py, and the NLI scoring + decision rule from agsc_nli.py — so a
future batch evaluator importing agsc_nli can never disagree with this CLI.

EXPECTED BEHAVIOUR (the point of v2) — and what was actually measured
---------------------------------------------------------------------
  "How do I return a damaged product?" / "How do I exchange a damaged product?"
      intent FLIP, high cosine (0.8694)
      expected -> GPTCache HIT, AGSC-KeyBERT HIT, AGSC-NLI MISS
      MEASURED -> all three HIT.  The gate does NOT fire on this pair:
        cross-encoder/nli-deberta-v3-small  min_entail = 0.9955
        cross-encoder/nli-MiniLM2-L6-H768   min_entail = 0.8890
      Both checkpoints confidently entail return <-> exchange in BOTH
      directions, so no nli_threshold below ~0.89 rejects it. This is not the
      interrogative-OOD effect: declarative rewrites ("I want to return a
      damaged product." / "...exchange...") score HIGHER, at 0.9958 / 0.9517.
      The cause is that NLI entailment is truth-compatibility, not intent
      identity — wanting to return something does not contradict wanting to
      exchange it. Pick a different showcase pair; see below.

  "Schedule doctor appointment" / "Schedule dental appointment"
      a real Cat D pair from datasets/dataset_4/cat_D.csv, cosine 0.8986
      -> GPTCache HIT, AGSC-KeyBERT HIT, AGSC-NLI MISS (min_entail 0.0003,
         argmax contradiction both directions)
      This is the pair that demonstrates the claim. On the first 12 Cat D rows
      of dataset_4 the gate rejects 10/12 at nli_threshold=0.5, all of which
      GPTCache HITs at tau=0.5 — so the mechanism works on the actual Cat D
      distribution even though the hand-written return/exchange pair escapes it.

  "How do I return a damaged product?" / "What's the process for sending back a
   faulty item?"
      SAME intent, different vocabulary, cosine 0.7347
      -> all three HIT (correct - the precision gate must not cost us this).
         min_entail 0.9974, as expected.

  "How do I cancel my subscription?" / "How do I track my order?"
      unrelated, cosine 0.3523
      -> all three MISS (correct - stage 1 rejects, NLI never runs)

Usage:
  python agsc_cli_v2.py "How do I return a damaged product?" \
                        "How do I exchange a damaged product?"

  python agsc_cli_v2.py QA QB --objective min_cat_d_fp_rate
  python agsc_cli_v2.py QA QB --nli-threshold 0.7
  python agsc_cli_v2.py QA QB --nli-model cross-encoder/nli-MiniLM2-L6-H768
  python agsc_cli_v2.py QA QB --embedder local --json
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agsc_cli as v1        # noqa: E402  (cosine + operating points, reused)
import agsc_nli as nli       # noqa: E402  (NLI scoring + decision, reused)


# ═══════════════════════════════════════════════════════════════════════════
# STAGED EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def run_agsc_nli(qa, qb, cos, tau, nli_threshold, nli_model):
    """
    Stage 1 (cosine >= tau, the GPTCache tau) -> Stage 2 (bidirectional NLI).

    The NLI model is loaded lazily and only if stage 1 passes, so an
    obviously-unrelated pair costs nothing beyond the embedding call.
    Decision itself is agsc_nli.nli_decision — not reimplemented here.
    """
    stage1_pass = bool(cos >= tau)

    trace = {
        "stage1": {
            "gate": "cosine >= tau (recall)",
            "cosine": cos,
            "tau": tau,
            "passed": stage1_pass,
        },
        "stage2": None,
    }

    if not stage1_pass:
        return {
            "method": "AGSC-NLI (staged)",
            "hit": 0,
            "cosine": cos,
            "overlap": None,
            "combined": cos,          # the deciding score was stage 1's
            "threshold": tau,
            "params": f"tau={tau:g}, nli_threshold={nli_threshold:g}",
            "decided_at": "stage 1",
            "nli_ran": False,
            "nli_scores": None,
            "min_entail": None,
            "trace": trace,
        }

    scores = nli.nli_scores(qa, qb, nli_model)
    keep, min_entail = nli.nli_decision(scores, nli_threshold)

    trace["stage2"] = {
        "gate": "min(p_entail both directions) >= nli_threshold (precision)",
        "p_entail_ab": scores["p_entail_ab"],
        "p_entail_ba": scores["p_entail_ba"],
        "min_entail": min_entail,
        "nli_threshold": nli_threshold,
        "kept": keep,
    }

    return {
        "method": "AGSC-NLI (staged)",
        "hit": int(keep),
        "cosine": cos,
        "overlap": None,
        "combined": min_entail,       # the deciding score was stage 2's
        "threshold": nli_threshold,
        "params": f"tau={tau:g}, nli_threshold={nli_threshold:g}",
        "decided_at": "stage 2",
        "nli_ran": True,
        "nli_scores": {k: v for k, v in scores.items() if k != "label_map"},
        "min_entail": min_entail,
        "trace": trace,
    }


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def print_report(qa, qb, cos, model, calibrated, note, results, objective,
                 nli_threshold, nli_model_id, show_anchors):
    print()
    print("=" * 74)
    print("AGSC CACHE DECISION  —  v2 (staged: cosine recall -> NLI precision)")
    print("=" * 74)
    print(f"  Query A : {qa}")
    print(f"  Query B : {qb}")
    print()
    print(f"  Embedding model : {model}")
    print(f"  Query cosine    : {cos:.4f}")
    print(f"  NLI model       : {nli_model_id}")
    print(f"  Operating point : {objective} (from tuned_operating_points.csv)")
    if not calibrated:
        print(f"  ** WARNING: {note}")
    print(f"  ** NOTE: {nli.UNTUNED_NOTE}")
    print(f"  ** NOTE: {nli.OOD_NOTE}")
    print()

    print("-" * 74)
    print(f"{'METHOD':<22}{'OVERLAP':>10}{'SCORE':>10}{'THRESH':>9}   DECISION")
    print("-" * 74)
    for r in results:
        ov = "     n/a" if r["overlap"] is None else f"{r['overlap']:8.4f}"
        print(f"{r['method']:<22}{ov:>10}{r['combined']:10.4f}{r['threshold']:9.2f}"
              f"   {v1.verdict(r['hit'])}")
    print("-" * 74)
    print("  (AGSC-NLI SCORE/THRESH show the gate that actually decided: cosine vs")
    print("   tau if it stopped at stage 1, min entailment vs nli_threshold if not.)")

    print()
    for r in results:
        print(f"  {r['method']}  [{r['params']}]")

        if r["method"].startswith("AGSC-NLI"):
            t1 = r["trace"]["stage1"]
            if t1["passed"]:
                print(f"    stage 1        : cosine {t1['cosine']:.4f} >= tau "
                      f"{t1['tau']:.2f}  ->  PASS (recall gate admitted the candidate)")
            else:
                print(f"    stage 1        : cosine {t1['cosine']:.4f} < tau "
                      f"{t1['tau']:.2f}  ->  MISS, stop (NLI never ran)")
                print()
                continue

            t2 = r["trace"]["stage2"]
            s = r["nli_scores"]
            print(f"    stage 2        : p_entail(A->B)={t2['p_entail_ab']:.4f}  "
                  f"p_entail(B->A)={t2['p_entail_ba']:.4f}  "
                  f"min={t2['min_entail']:.4f}")
            print(f"                     min {'>=' if r['hit'] else '<'} "
                  f"nli_threshold {nli_threshold:.2f}  ->  "
                  f"{'KEEP (HIT)' if r['hit'] else 'REJECT (MISS)'}")
            print(f"    A->B probs     : entail={s['p_entail_ab']:.4f}  "
                  f"neutral={s['p_neutral_ab']:.4f}  "
                  f"contra={s['p_contra_ab']:.4f}   (argmax: {s['pred_label_ab']})")
            print(f"    B->A probs     : entail={s['p_entail_ba']:.4f}  "
                  f"neutral={s['p_neutral_ba']:.4f}  "
                  f"contra={s['p_contra_ba']:.4f}   (argmax: {s['pred_label_ba']})")

        elif r["overlap"] is not None:
            print(f"    overlap metric : {r['overlap_kind']}")
            if show_anchors:
                print(f"    anchors A      : {r['anchors_a']}")
                print(f"    anchors B      : {r['anchors_b']}")
            if r["prefiltered"]:
                print(f"    stage 1        : REJECTED - overlap {r['overlap']:.4f} < tau_a")
            else:
                t = r["threshold"]
                print(f"    stage 2        : {r['combined']:.4f} "
                      f"{'>=' if r['hit'] else '<'} {t:.2f}  ->  "
                      f"{'HIT' if r['hit'] else 'MISS'}")
        else:
            print(f"    stage 1        : {r['cosine']:.4f} "
                  f"{'>=' if r['hit'] else '<'} {r['threshold']:.2f}  ->  "
                  f"{'HIT' if r['hit'] else 'MISS'}")
        print()

    print(f"  {claim_check(results)}")
    print()

    decisions = {r["hit"] for r in results}
    if len(decisions) == 1:
        print(f"  All three methods agree: {v1.verdict(decisions.pop())}")
    else:
        print("  Methods DISAGREE - see per-method breakdown above.")
    print()


def claim_check(results):
    """
    The central claim of v2: at a MATCHED operating point, the NLI precision
    gate rejects hits the cosine baseline accepts. One pair is an illustration,
    not evidence — the batch evaluator is what settles it.
    """
    by_method = {r["method"]: r for r in results}
    base = by_method["GPTCache (baseline)"]
    staged = by_method["AGSC-NLI (staged)"]

    if base["hit"] and not staged["hit"]:
        return ("[CENTRAL CLAIM CHECK] YES - AGSC-NLI rejected a pair GPTCache "
                "accepted (same tau).")
    if base["hit"] and staged["hit"]:
        return ("[CENTRAL CLAIM CHECK] no - both HIT; the precision gate agreed "
                "with the baseline here.")
    if not base["hit"] and not staged["hit"]:
        return ("[CENTRAL CLAIM CHECK] n/a - GPTCache already MISSed at stage 1, "
                "so there was nothing for the NLI gate to reject.")
    return ("[CENTRAL CLAIM CHECK] unexpected - AGSC-NLI HIT while GPTCache MISSed; "
            "impossible at a matched tau, check the operating point.")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Compare GPTCache / AGSC-KeyBERT / AGSC-NLI (staged) cache "
                    "decisions on one query pair.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='example:\n  python agsc_cli_v2.py "How do I return a damaged product?" '
               '"How do I exchange a damaged product?"',
    )
    p.add_argument("query_a", help="cached query")
    p.add_argument("query_b", help="incoming query")
    p.add_argument("--objective", default="max_f1",
                   help="which tuned operating point to use (default: max_f1)")
    p.add_argument("--embedder", choices=["openai", "local", "auto"], default="auto",
                   help="query embedding backend (default: auto = openai, fall back to local)")
    p.add_argument("--nli-threshold", type=float, dest="nli_threshold",
                   default=nli.DEFAULT_NLI_THRESHOLD,
                   help=f"stage-2 min-entailment threshold "
                        f"(default: {nli.DEFAULT_NLI_THRESHOLD:g}, UNTUNED)")
    p.add_argument("--nli-model", dest="nli_model", default=nli.DEFAULT_NLI_MODEL,
                   help=f"NLI cross-encoder, alias or HF id "
                        f"(default: {nli.DEFAULT_NLI_MODEL})")
    p.add_argument("--alpha", type=float, help="override anchor weight for AGSC-KeyBERT")
    p.add_argument("--tau-h", type=float, dest="tau_h", help="override hit threshold")
    p.add_argument("--tau-a", type=float, dest="tau_a", help="override anchor pre-filter")
    p.add_argument("--tau", type=float,
                   help="override the shared cosine threshold (GPTCache and AGSC-NLI stage 1)")
    p.add_argument("--no-anchors", action="store_true", help="hide extracted anchor sets")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    args = p.parse_args()

    pts = v1.load_operating_points(args.objective)

    def pick(method, key, override):
        return override if override is not None else pts[method][key]

    # Stage 1 shares the GPTCache tau by construction — matched operating point.
    tau = pick("gptcache", "tau", args.tau)

    cos, model, calibrated, note = v1.resolve_cosine(args.query_a, args.query_b,
                                                     args.embedder)

    results = [
        v1.run_gptcache(cos, tau),
        v1.run_agsc(args.query_a, args.query_b, cos, "keybert",
                    pick("agsc_keybert", "alpha", args.alpha),
                    pick("agsc_keybert", "tau_h", args.tau_h),
                    pick("agsc_keybert", "tau_a", args.tau_a),
                    "AGSC-KeyBERT"),
        run_agsc_nli(args.query_a, args.query_b, cos, tau,
                     args.nli_threshold, args.nli_model),
    ]

    nli_model_id = nli.resolve_model_name(args.nli_model)

    if args.json:
        print(json.dumps({
            "version": 2,
            "query_a": args.query_a,
            "query_b": args.query_b,
            "embedding_model": model,
            "cosine": cos,
            "calibrated": calibrated,
            "note": note,
            "objective": args.objective,
            "tau": tau,
            "nli_model": nli_model_id,
            "nli_threshold": args.nli_threshold,
            "nli_threshold_tuned": False,
            "notes": [nli.UNTUNED_NOTE, nli.OOD_NOTE],
            "central_claim_check": claim_check(results),
            "results": results,
        }, indent=2))
    else:
        print_report(args.query_a, args.query_b, cos, model, calibrated, note,
                     results, args.objective, args.nli_threshold, nli_model_id,
                     show_anchors=not args.no_anchors)


if __name__ == "__main__":
    main()
