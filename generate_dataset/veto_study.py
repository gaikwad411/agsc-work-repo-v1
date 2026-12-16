"""
veto_study.py - every verification veto under ONE protocol (thesis Tables 5.5, 5.6, Annexure D)
===============================================================================================

Two-stage decision (thesis Eq. 4.5):
    HIT  <=>  cos(q, q_c) >= theta_g   AND   v(q, q_c) >= t

Verifiers v (all scored on the same pairs, same gate, same folds):
  yake_overlap     Jaccard of YAKE anchors            (Eq. 4.1, as a separate veto score)
  keybert_overlap  cosine of mean KeyBERT anchor emb. (Eq. 4.2, as a separate veto score)
  wordnet          WordNet verb-mismatch score         (wordnet_veto.py, Section 4.5.1)
  qqp              cross-encoder/quora-distilroberta-base, P(duplicate)
  nli_mutual       min(P_entail(a->b), P_entail(b->a))  (Eq. 4.6, the strict rule)
  nli_contra       1 - max(P_contra(a->b), P_contra(b->a))  (veto only on contradiction)
  nli_onedir       max(P_entail(a->b), P_entail(b->a))  (entailment in one direction)
  llm_<model>      judge P(YES) (gpt-4o-mini, log-probs) or YES=1/NO=0 (Ollama), read
                   from the judgment caches written by llm_veto.py (no new LLM calls)

Anchor extraction/similarity is imported from evaluate_agsc_v5.py, and the
evaluation (threshold grids, 5x5 repeated CV, paired bootstrap on Category D)
from nli_veto.py, so these numbers sit directly next to the earlier runs.

For each target share of correct hits kept (default 95 / 90 / 80 %):
    theta_g alone (cosine raised)   vs   theta_g + veto t,
both tuned on training folds, scored on held-out folds.

Usage
  python veto_study.py dataset_6 --scope BD                      # Table 5.5 (S2)
  python veto_study.py dataset_9 --scope all --llm openai:gpt-4o-mini ollama:qwen2.5:3b   # Table 5.6 (R1)

Scores are cached in results/veto_study/<dataset>_<scope>_scores.csv; a rerun
only computes missing verifiers (--force to recompute).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import nli_veto as nv

OUT_DIR = os.path.join("results", "veto_study")
NLI_ID = "cross-encoder/nli-deberta-v3-small"
QQP_ID = "cross-encoder/quora-distilroberta-base"
NLI_RULES = ("nli_mutual", "nli_contra", "nli_onedir")
# Decision used when a verifier is applied as a plain binary rule (no sweep).
BINARY_CUT = {"wordnet": 1e-9, "qqp": 0.5, "nli_mutual": 0.5, "nli_contra": 0.5,
              "nli_onedir": 0.5}


# ═══════════════════════════════════════════════════════════════════════════
# SCORERS
# ═══════════════════════════════════════════════════════════════════════════

def _softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class NLI:
    """Keeps all three class probabilities in both directions, so every NLI
    decision rule is derived from ONE model pass."""

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(NLI_ID, device="cpu")
        cfg = getattr(self.model, "config", None) or self.model.model.config
        labels = {i: str(l).lower() for i, l in cfg.id2label.items()}
        self.ent = next(i for i, l in labels.items() if "entail" in l)
        self.con = next(i for i, l in labels.items() if "contra" in l)

    def probs(self, a, b, batch_size=32):
        fwd = _softmax(self.model.predict(list(zip(a, b)), batch_size=batch_size, show_progress_bar=False))
        bwd = _softmax(self.model.predict(list(zip(b, a)), batch_size=batch_size, show_progress_bar=False))
        return {"pe_fwd": fwd[:, self.ent], "pe_bwd": bwd[:, self.ent],
                "pc_fwd": fwd[:, self.con], "pc_bwd": bwd[:, self.con]}


def nli_rules(p):
    return {"nli_mutual": np.minimum(p["pe_fwd"], p["pe_bwd"]),
            "nli_contra": 1.0 - np.maximum(p["pc_fwd"], p["pc_bwd"]),
            "nli_onedir": np.maximum(p["pe_fwd"], p["pe_bwd"])}


def time_per_pair(fn, a, b, n=100):
    """Mean / p95 ms per pair at batch size 1 (the online case), after one warm-up."""
    idx = np.random.default_rng(0).choice(len(a), size=min(n, len(a)), replace=False)
    fn([a[idx[0]]], [b[idx[0]]])
    t = []
    for i in idx:
        t0 = time.perf_counter()
        fn([a[i]], [b[i]])
        t.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95))}


def score_anchors(a, b, extractor):
    import evaluate_agsc_v5 as v5
    v5.init_extractor(extractor)
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        out.append(v5.compute_anchor_similarity(v5.get_anchors(x, extractor),
                                                v5.get_anchors(y, extractor), extractor))
        if (i + 1) % 250 == 0:
            print(f"    {extractor}: {i + 1}/{len(a)}", end="\r", flush=True)
    print()
    return np.array(out)


def load_llm_cache(spec):
    backend, model = spec.split(":", 1)
    path = os.path.join("results", f"llm_cache_{backend}_{model.replace(':', '_').replace('/', '_')}.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"No judgment cache {path}. Run llm_veto.py first.")
    cache = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            cache[(r["a"], r["b"])] = (r["score"], r["ms"])
    return f"llm_{model.replace(':', '_').replace('.', '_')}", cache


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--scope", choices=["BD", "all"], default="BD")
    p.add_argument("--floor", type=float, default=0.5)
    p.add_argument("--targets", nargs="+", type=float, default=[0.95, 0.9, 0.8])
    p.add_argument("--verifiers", nargs="+",
                   default=["yake_overlap", "keybert_overlap", "wordnet", "qqp", "nli"])
    p.add_argument("--llm", nargs="*", default=[], help="backend:model, e.g. openai:gpt-4o-mini")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{args.dataset}_{args.scope}"
    score_path = os.path.join(OUT_DIR, f"{tag}_scores.csv")
    lat_path = os.path.join(OUT_DIR, f"{tag}_latency.json")

    df = nv.load_pairs(args.dataset)
    if args.scope == "BD":
        df = df[df["category"].isin(["B", "D"])].reset_index(drop=True)
    if os.path.exists(score_path) and not args.force:
        cached = pd.read_csv(score_path)
        assert len(cached) == len(df) and (cached["query_a"].astype(str).values == df["query_a"].astype(str).values).all()
        df = cached
    latency = json.load(open(lat_path)) if os.path.exists(lat_path) and not args.force else {}

    y, cos = df["y"].to_numpy(), df["cos"].to_numpy()
    is_d = (df["category"] == "D").to_numpy()
    gate = cos >= args.floor
    a_all, b_all = df["query_a"].astype(str).tolist(), df["query_b"].astype(str).tolist()
    a = [x for x, g in zip(a_all, gate) if g]
    b = [x for x, g in zip(b_all, gate) if g]
    print(f"{args.dataset} scope={args.scope}: {len(df)} pairs ({(y == 1).sum()} same-intent, "
          f"{(y == 0).sum()} different, {is_d.sum()} Category D); {gate.sum()} pass the cosine floor {args.floor}")

    def put(col, vals):
        sc = np.full(len(df), -1.0)  # below the floor: never verified, always rejected
        sc[gate] = vals
        df[col] = sc

    for v in args.verifiers:
        cols = NLI_RULES if v == "nli" else (v,)
        if all(c in df.columns for c in cols) and not args.force:
            print(f"  {v}: cached")
            continue
        t0 = time.perf_counter()
        print(f"  scoring {v} ...", flush=True)
        if v in ("yake_overlap", "keybert_overlap"):
            put(v, score_anchors(a, b, v.split("_")[0]))
        elif v == "wordnet":
            import wordnet_veto as wv
            put(v, np.array([wv.wordnet_score(x, z) for x, z in zip(a, b)]))
            wv.main_verbs.cache_clear()
            latency[v] = time_per_pair(lambda x, z: [wv.wordnet_score(x[0] + " ", z[0] + " ")], a, b)
        elif v == "qqp":
            scorer = nv.Scorer("qqp")
            put(v, scorer.score(a, b))
            latency[v] = scorer.latency(a, b)
        elif v == "nli":
            nli = NLI()
            probs = nli.probs(a, b)
            for k, vals in probs.items():
                put(k, vals)
            for k, vals in nli_rules(probs).items():
                put(k, vals)
            lat = time_per_pair(lambda x, z: nli.probs(x, z, batch_size=1), a, b)
            for k in NLI_RULES:
                latency[k] = lat
        print(f"    done in {time.perf_counter() - t0:.0f}s"
              + (f"; latency {latency[cols[0]]['mean_ms']:.1f} ms/pair" if cols[0] in latency else ""))

    llm_cols = []
    for spec in args.llm:
        col, cache = load_llm_cache(spec)
        missing = [(x, z) for x, z in zip(a, b) if (x, z) not in cache]
        if missing:
            raise SystemExit(f"{spec}: {len(missing)} gated pairs have no cached judgment.")
        put(col, np.array([cache[(x, z)][0] for x, z in zip(a, b)]))
        ms = np.array([cache[(x, z)][1] for x, z in zip(a, b)])
        latency[col] = {"mean_ms": float(ms.mean()), "p95_ms": float(np.percentile(ms, 95))}
        BINARY_CUT[col] = 0.5
        llm_cols.append(col)

    df.to_csv(score_path, index=False)
    with open(lat_path, "w") as fh:
        json.dump(latency, fh, indent=2)

    # ── evaluation: identical folds / grids / bootstrap for every verifier ────
    verifier_cols = [c for v in args.verifiers for c in (NLI_RULES if v == "nli" else (v,))] + llm_cols
    pos, neg_d = (y == 1) & gate, is_d & gate
    rows = []
    for col in verifier_cols:
        sc = df[col].to_numpy()
        auc = nv_auc(sc[pos | neg_d], y[pos | neg_d])
        cut = BINARY_CUT.get(col)
        bin_kept = float((sc[y == 1] >= cut).mean()) if cut is not None else np.nan
        bin_d = float((sc[is_d] >= cut).mean()) if cut is not None else np.nan
        for frac in args.targets:
            pb, pv = nv.cv_eval(cos, sc, y, frac)
            kb, db, _ = nv.rates(pb, y, is_d)
            kv, dv, _ = nv.rates(pv, y, is_d)
            lo, hi = nv.bootstrap_diff(pb, pv, is_d)
            th, tau = nv.fit(cos, sc, y, frac, veto=True)  # full-data operating point, for reference
            rows.append({"verifier": col, "target": frac,
                         "cos_kept": kb, "cos_catD_served": db,
                         "veto_kept": kv, "veto_catD_served": dv,
                         "diff": dv - db, "ci_lo": lo, "ci_hi": hi,
                         "significant": bool(hi < 0 or lo > 0),
                         "theta_g_full": th, "t_full": tau,
                         "auc_pos_vs_D": auc, "binary_kept": bin_kept, "binary_catD_served": bin_d,
                         "latency_mean_ms": latency.get(col, {}).get("mean_ms", np.nan),
                         "latency_p95_ms": latency.get(col, {}).get("p95_ms", np.nan)})
        r = rows[-1]
        print(f"  {col:16s} AUC(B vs D) {auc:.3f} | " + " | ".join(
            f"{x['target']:.0%}: D {x['cos_catD_served']:.1%}->{x['veto_catD_served']:.1%}"
            f"{'*' if x['significant'] else ''}" for x in rows if x["verifier"] == col))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, f"{tag}_frontier.csv"), index=False)
    print(f"\nSaved {score_path} and {tag}_frontier.csv in {OUT_DIR}")


def nv_auc(s, y):
    r = pd.Series(s).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


if __name__ == "__main__":
    main()
