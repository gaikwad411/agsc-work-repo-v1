"""
nli_veto.py - Step 3: cosine gate + cross-encoder veto, focused on Category D
=============================================================================

Two-stage cache decision:
  Gate 1  cosine(q, cached) >= theta         (cheap; proposes a hit)
  Gate 2  intent check by a cross-encoder    (vetoes the hit if intent differs)

Veto signals (both models read the two queries together):
  nli  : cross-encoder/nli-deberta-v3-small
         score = min( P(entail | a->b), P(entail | b->a) )   - mutual entailment
  qqp  : cross-encoder/quora-distilroberta-base
         score = P(duplicate question)
A hit survives Gate 2 only if score >= tau.

Evaluation (Category D focus)
  For a target share of genuine hits kept (90 / 80 / 70 %), compare how many
  Category D pairs are still wrongly served by
     cosine alone (theta raised)   vs   cosine + veto (theta, tau)
  Thresholds are tuned on training folds and scored on held-out folds
  (5-fold CV repeated 5 times), plus a paired bootstrap on the difference.
  --scope BD  : only Category B (positives) and D (negatives)  [default]
  --scope all : every pair in the dataset

Latency: measured per pair at batch size 1 on your CPU (the online case).

Only pairs with cosine >= --floor are sent to the cross-encoder; everything
below the floor is rejected by Gate 1 at any threshold considered, so this is
also how a real cascade would run.

Usage
  python nli_veto.py dataset_6
  python nli_veto.py dataset_6 --models nli qqp --floor 0.5
  python nli_veto.py dataset_9 --scope all          # e.g. a replay dataset

Requires: pip install sentence-transformers torch  (CPU is fine)
Outputs:  results/<dataset>_veto_<timestamp>/ (scores.csv, summary.json, frontier.csv)
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

MODEL_IDS = {
    "nli": "cross-encoder/nli-deberta-v3-small",
    "qqp": "cross-encoder/quora-distilroberta-base",
}


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def load_pairs(dataset):
    frames = []
    for c in "ABCD":
        path = os.path.join("datasets", dataset, f"cat_{c}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["category"] = c
            frames.append(df)
    if not frames:
        raise SystemExit(f"No cat_*.csv files in datasets/{dataset}")
    df = pd.concat(frames, ignore_index=True)
    df["y"] = df["intent_equivalent"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int)
    df["cos"] = df["cosine_similarity"].astype(float)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# SCORERS
# ═══════════════════════════════════════════════════════════════════════════

def _softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


class Scorer:
    def __init__(self, name, fake=False):
        self.name, self.fake = name, fake
        if fake:
            return
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(MODEL_IDS[name], device="cpu")
        if name == "nli":
            cfg = getattr(self.model, "config", None) or self.model.model.config
            labels = {i: str(l).lower() for i, l in cfg.id2label.items()}
            self.entail_idx = next((i for i, l in labels.items() if "entail" in l), 1)

    def _predict(self, pairs, batch_size):
        return self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    def score(self, a_list, b_list, batch_size=32):
        if self.fake:  # offline test mode only
            return np.array([np.random.default_rng(abs(hash(a + b)) % 2**32).random()
                             for a, b in zip(a_list, b_list)])
        if self.name == "nli":
            fwd = _softmax(self._predict(list(zip(a_list, b_list)), batch_size))[:, self.entail_idx]
            bwd = _softmax(self._predict(list(zip(b_list, a_list)), batch_size))[:, self.entail_idx]
            return np.minimum(fwd, bwd)
        out = np.asarray(self._predict(list(zip(a_list, b_list)), batch_size), dtype=float).ravel()
        return out if (out.min() >= 0 and out.max() <= 1) else _sigmoid(out)

    def latency(self, a_list, b_list, n=100):
        """Per-pair latency at batch size 1 (what an online cache lookup pays)."""
        if self.fake:
            return {"mean_ms": 0.0, "p95_ms": 0.0}
        idx = np.random.default_rng(0).choice(len(a_list), size=min(n, len(a_list)), replace=False)
        self.score([a_list[idx[0]]], [b_list[idx[0]]], batch_size=1)  # warm-up
        times = []
        for i in idx:
            t0 = time.perf_counter()
            self.score([a_list[i]], [b_list[i]], batch_size=1)
            times.append((time.perf_counter() - t0) * 1000)
        return {"mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95))}


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

THETAS = np.round(np.arange(0.50, 0.96, 0.01), 2)
TAUS = np.round(np.arange(0.0, 1.0001, 0.02), 2)


def fit(cos, sc, y, frac, veto):
    """Thresholds keeping >= frac of positives with the fewest negatives served."""
    need = int(np.ceil(frac * (y == 1).sum()))
    best = (np.inf, None)
    for th in THETAS:
        g = cos >= th
        for tau in (TAUS if veto else [-1.0]):
            keep = g & (sc >= tau)
            if keep[y == 1].sum() >= need:
                fp = keep[y == 0].sum()
                if fp < best[0]:
                    best = (fp, (th, tau))
    return best[1] or (THETAS[0], -1.0)


def cv_eval(cos, sc, y, frac, reps=5, k=5, seed=0):
    rng = np.random.default_rng(seed)
    pred_base = np.zeros((reps, len(y)), bool)
    pred_veto = np.zeros((reps, len(y)), bool)
    for r in range(reps):
        folds = np.zeros(len(y), int)
        for cls in (0, 1):
            ix = np.where(y == cls)[0]
            rng.shuffle(ix)
            folds[ix] = np.arange(len(ix)) % k
        for f in range(k):
            tr, te = folds != f, folds == f
            th, _ = fit(cos[tr], sc[tr], y[tr], frac, veto=False)
            pred_base[r, te] = cos[te] >= th
            th, tau = fit(cos[tr], sc[tr], y[tr], frac, veto=True)
            pred_veto[r, te] = (cos[te] >= th) & (sc[te] >= tau)
    return pred_base, pred_veto


def rates(pred, y, is_d):
    """pred: reps x n boolean. Returns positives kept and Category D served, averaged over reps."""
    kept = pred[:, y == 1].mean()
    d_served = pred[:, is_d].mean() if is_d.any() else np.nan
    neg_served = pred[:, y == 0].mean()
    return kept, d_served, neg_served


def bootstrap_diff(pred_base, pred_veto, is_d, n=1000, seed=1):
    """Paired bootstrap over Category D pairs: veto D-served minus cosine D-served."""
    rng = np.random.default_rng(seed)
    d_idx = np.where(is_d)[0]
    b = pred_base[:, d_idx].mean(axis=0)
    v = pred_veto[:, d_idx].mean(axis=0)
    diffs = [(v[s] - b[s]).mean() for s in (rng.integers(0, len(d_idx), len(d_idx)) for _ in range(n))]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--models", nargs="+", default=["nli", "qqp"], choices=list(MODEL_IDS))
    p.add_argument("--scope", choices=["BD", "all"], default="BD")
    p.add_argument("--floor", type=float, default=0.5,
                   help="pairs below this cosine are rejected by Gate 1 and never scored")
    p.add_argument("--targets", nargs="+", type=float, default=[0.9, 0.8, 0.7])
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    df = load_pairs(args.dataset)
    if args.scope == "BD":
        df = df[df["category"].isin(["B", "D"])].reset_index(drop=True)
    y = df["y"].to_numpy()
    cos = df["cos"].to_numpy()
    is_d = (df["category"] == "D").to_numpy()
    gate = cos >= args.floor
    print(f"{args.dataset} scope={args.scope}: {len(df)} pairs "
          f"({(y == 1).sum()} same-intent, {(y == 0).sum()} different, {is_d.sum()} Category D); "
          f"{gate.sum()} pass cosine floor {args.floor} and go to the cross-encoder")

    out = os.path.join("results", f"{args.dataset}_veto_{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(out, exist_ok=True)
    summary = {"dataset": args.dataset, "scope": args.scope, "floor": args.floor,
               "n_pairs": int(len(df)), "n_catD": int(is_d.sum()),
               "n_scored": int(gate.sum()), "models": {}}
    frontier = []

    for name in args.models:
        print(f"\n=== {name}: {MODEL_IDS[name]} ===")
        scorer = Scorer(name, fake=args.fake)
        sc = np.full(len(df), -1.0)  # below the floor: never scored, always rejected
        a = df.loc[gate, "query_a"].astype(str).tolist()
        b = df.loc[gate, "query_b"].astype(str).tolist()
        t0 = time.perf_counter()
        sc[gate] = scorer.score(a, b)
        print(f"  scored {gate.sum()} pairs in {time.perf_counter() - t0:.1f}s")
        lat = scorer.latency(a, b)
        print(f"  latency per lookup (batch 1, CPU): mean {lat['mean_ms']:.1f} ms, p95 {lat['p95_ms']:.1f} ms")
        df[f"score_{name}"] = sc

        # how well does the score alone separate B from D?
        if is_d.any() and (y == 1).any():
            pos, dd = sc[(y == 1) & gate], sc[is_d & gate]
            print(f"  mean score: same-intent {pos.mean():.3f} | Category D {dd.mean():.3f}")

        res = {"latency": lat, "targets": {}}
        print(f"  {'target kept':>11s} | {'cosine alone':>24s} | {'cosine + ' + name + ' veto':>28s} | D diff 95% CI")
        for frac in args.targets:
            pb, pv = cv_eval(cos, sc, y, frac)
            kb, db, nb = rates(pb, y, is_d)
            kv, dv, nv = rates(pv, y, is_d)
            lo, hi = bootstrap_diff(pb, pv, is_d) if is_d.any() else (np.nan, np.nan)
            sig = "significant" if hi < 0 or lo > 0 else "n.s."
            print(f"  {frac:>10.0%} | kept {kb:6.1%}  D served {db:6.1%} | "
                  f"kept {kv:6.1%}  D served {dv:6.1%}      | [{lo:+.3f}, {hi:+.3f}] {sig}")
            res["targets"][str(frac)] = {
                "cosine": {"kept": kb, "catD_served": db, "neg_served": nb},
                "veto": {"kept": kv, "catD_served": dv, "neg_served": nv},
                "catD_diff_ci": [lo, hi],
            }
            frontier.append({"model": name, "target": frac, "cos_kept": kb, "cos_catD_served": db,
                             "veto_kept": kv, "veto_catD_served": dv, "ci_lo": lo, "ci_hi": hi})
        summary["models"][name] = res

    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    pd.DataFrame(frontier).to_csv(os.path.join(out, "frontier.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    if args.fake:
        print("\n*** FAKE SCORES - test run only ***")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()