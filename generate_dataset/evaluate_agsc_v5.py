"""
AGSC Evaluation v5 - matched-threshold baselines
================================================

Changes from v4
---------------
1. Baseline fairness. The v4 script compared GPTCache at theta=0.7 against AGSC
   at tau_h=0.5, so part of the reported F1 gain came from the threshold, not the
   anchors. v5 reports all of the following on the same predictions:
     - GPTCache @ legacy theta (0.7)      -> continuity with the submitted paper
     - GPTCache @ matched theta (= tau_h) -> same threshold as AGSC
     - GPTCache @ CV-tuned theta          -> threshold chosen by k-fold CV
     - AGSC     @ tau_h                   -> as configured
     - AGSC     @ CV-tuned tau_h          -> threshold chosen by k-fold CV
   "Tuned vs tuned" is the fairest comparison: each system gets its own best
   threshold, chosen on training folds and scored on held-out folds.
2. Threshold-free metrics: ROC-AUC and Average Precision of cosine vs the
   AGSC combined score (does the anchor signal rank pairs better at all?).
3. Paired, category-stratified bootstrap 95% CIs for F1 / precision and for the
   AGSC - baseline difference.
4. Optional alpha sweep (--alpha-sweep) that reuses cached anchors, replacing
   the separate ablation run, and includes the matched baseline for reference.
5. Anchors and anchor embeddings are cached (v4 extracted every query twice).
6. Extractors load lazily, so a YAKE run never loads KeyBERT / torch.
7. argparse CLI; outputs a paper-ready markdown table and a run config JSON.

Anchor extraction and similarity logic are unchanged from v4, so YAKE /
KeyBERT anchor overlaps should reproduce the v4 numbers exactly.

Usage
-----
  python evaluate_agsc_v5.py dataset_1 --extractor yake
  python evaluate_agsc_v5.py dataset_1 --extractor keybert --alpha 0.5 --tau-h 0.5
  python evaluate_agsc_v5.py dataset_1 --extractor yake --alpha-sweep
  python evaluate_agsc_v5.py dataset_1 --extractor keybert --bootstrap 2000 --cv-folds 5

Dataset layout (unchanged): datasets/<name>/cat_A.csv ... cat_D.csv with
columns query_a, query_b, intent_equivalent, cosine_similarity[, category].
"""

import argparse
import json
import os
import re
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

CATEGORIES = ["A", "B", "C", "D"]
THRESHOLD_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)

# ═══════════════════════════════════════════════════════════════════════════
# EXTRACTORS (lazy-loaded)
# ═══════════════════════════════════════════════════════════════════════════

_yake = None
_kw_model = None
_st_model = None


def init_extractor(method):
    """Load only what the chosen extractor needs."""
    global _yake, _kw_model, _st_model
    if method == "yake":
        try:
            import yake
            # Same config as v4: top=5 candidates, first 3 kept as anchors.
            _yake = yake.KeywordExtractor(top=5, stopwords=None)
        except ImportError:
            print("WARNING: YAKE not installed (pip install yake). Using simple extraction.")
    elif method == "keybert":
        try:
            from keybert import KeyBERT
            _kw_model = KeyBERT(model="all-MiniLM-L6-v2")
        except ImportError:
            print("WARNING: KeyBERT not installed. Using simple extraction.")
        try:
            from sentence_transformers import SentenceTransformer
            _st_model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            print("WARNING: sentence-transformers not installed. "
                  "KeyBERT anchor similarity will fall back to Jaccard.")


_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "a", "an", "of", "to", "in",
    "for", "on", "with", "at", "by", "from", "how", "what", "why", "when", "where",
    "who", "which", "do", "does", "did", "can", "could", "would", "should", "will",
    "may", "might", "i", "my", "me", "we", "our", "you", "your", "it", "its", "this",
    "that", "and", "or", "but", "if", "not", "no", "so", "they", "them", "there",
    "their", "he", "she", "his", "her", "had", "has", "have", "get", "set", "need",
    "want", "know", "find", "see", "look", "just", "also", "more", "any", "all",
    "some", "very", "much", "well", "still", "never", "always", "about", "into",
    "than", "then", "here", "other", "same", "own", "out", "even", "back", "down",
    "after", "before", "up", "right", "way", "time", "new", "old", "good", "best",
    "first", "last", "long", "make", "use", "go", "come", "take", "put", "show",
    "tell", "give", "let", "help", "please", "try", "sure", "okay", "yes",
    "hi", "hello", "thanks", "thank", "sorry", "ok", "hey", "dear",
}


def extract_anchors_simple(text, top_n=5):
    words = re.findall(r"\b[a-z][a-z0-9+#._-]*\b", text.lower())
    anchors = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    return set(sorted(set(anchors), key=len, reverse=True)[:top_n])


def extract_anchors_yake(text, top_n=3):
    kws = _yake.extract_keywords(text)
    return set(kw.lower() for kw, _ in kws[:top_n])


def extract_anchors_keybert(text, top_n=3):
    kws = _kw_model.extract_keywords(
        text, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=top_n
    )
    return set(kw.lower() for kw, _ in kws)


@lru_cache(maxsize=None)
def get_anchors(text, method):
    """Cached anchor extraction; returns a frozenset. Same fallback chain as v4."""
    anchors = set()
    if method == "keybert" and _kw_model is not None:
        anchors = extract_anchors_keybert(text)
    elif method == "yake" and _yake is not None:
        anchors = extract_anchors_yake(text)
    if not anchors:
        anchors = extract_anchors_simple(text)
    return frozenset(anchors)


# ═══════════════════════════════════════════════════════════════════════════
# ANCHOR SIMILARITY (unchanged logic from v4)
# ═══════════════════════════════════════════════════════════════════════════

def jaccard_overlap(set_a, set_b):
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


@lru_cache(maxsize=None)
def _phrase_embedding(phrase):
    return _st_model.encode([phrase], convert_to_numpy=True)[0]


@lru_cache(maxsize=None)
def _mean_anchor_embedding(anchor_set):
    # Sorted for determinism; mean is order-independent anyway.
    return np.mean([_phrase_embedding(p) for p in sorted(anchor_set)], axis=0)


def anchor_embedding_similarity(set_a, set_b):
    if _st_model is None or not set_a or not set_b:
        return jaccard_overlap(set_a, set_b)
    try:
        ea = _mean_anchor_embedding(set_a)
        eb = _mean_anchor_embedding(set_b)
        cos = float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb)))
        return max(0.0, cos)
    except Exception:
        return jaccard_overlap(set_a, set_b)


def compute_anchor_similarity(set_a, set_b, method):
    if method == "keybert":
        return anchor_embedding_similarity(set_a, set_b)
    return jaccard_overlap(set_a, set_b)


def combined_score(overlap, cosine, alpha, tau_a):
    """Vectorised AGSC score. Pairs failing the Stage-1 gate get score 0."""
    overlap = np.asarray(overlap, dtype=float)
    cosine = np.asarray(cosine, dtype=float)
    score = alpha * overlap + (1.0 - alpha) * cosine
    return np.where(overlap < tau_a, 0.0, score)


# ═══════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════

def confusion(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    """Precision / recall / F1. NaN where undefined (single-class categories)."""
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    if np.isnan(prec) or np.isnan(rec):
        f1 = float("nan")
    elif prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def f1_fast(y, pred):
    """F1 for threshold search / bootstrap: 0.0 instead of NaN when undefined."""
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2 * tp / denom


def precision_fast(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    return 0.0 if tp + fp == 0 else tp / (tp + fp)


def roc_auc(scores, y):
    """Mann-Whitney ROC-AUC with average ranks for ties."""
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(scores, y):
    y = np.asarray(y, dtype=int)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    ys = y[order]
    tp_cum = np.cumsum(ys)
    prec_at_k = tp_cum / np.arange(1, len(ys) + 1)
    return float((prec_at_k * ys).sum() / ys.sum())


# ═══════════════════════════════════════════════════════════════════════════
# THRESHOLD TUNING (k-fold CV, stratified by category)
# ═══════════════════════════════════════════════════════════════════════════

def best_threshold(scores, y):
    """Threshold maximising F1; ties broken toward the higher (more conservative) value."""
    best_f1, best_t = -1.0, None
    for t in THRESHOLD_GRID:
        f = f1_fast(y, (scores >= t).astype(int))
        if f >= best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def make_folds(strata, k, seed):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(strata), dtype=int)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % k
    return folds


def cv_tuned_predictions(scores, y, folds):
    """Choose the threshold on k-1 folds, apply it to the held-out fold."""
    pred = np.zeros(len(y), dtype=int)
    thresholds = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        t = best_threshold(scores[train], y[train])
        thresholds.append(t)
        pred[test] = (scores[test] >= t).astype(int)
    return pred, thresholds


# ═══════════════════════════════════════════════════════════════════════════
# BOOTSTRAP (paired, stratified by category)
# ═══════════════════════════════════════════════════════════════════════════

def bootstrap_compare(y, pred_base, pred_agsc, strata, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    out = {k: [] for k in ("f1_base", "f1_agsc", "f1_diff",
                           "p_base", "p_agsc", "p_diff")}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        yb = y[idx]
        fb, fa = f1_fast(yb, pred_base[idx]), f1_fast(yb, pred_agsc[idx])
        pb, pa = precision_fast(yb, pred_base[idx]), precision_fast(yb, pred_agsc[idx])
        out["f1_base"].append(fb)
        out["f1_agsc"].append(fa)
        out["f1_diff"].append(fa - fb)
        out["p_base"].append(pb)
        out["p_agsc"].append(pa)
        out["p_diff"].append(pa - pb)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in out.items()}


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING + ANCHOR SCORING
# ═══════════════════════════════════════════════════════════════════════════

def load_dataset(dataset_name):
    frames = []
    for cat in CATEGORIES:
        path = os.path.join("datasets", dataset_name, f"cat_{cat}.csv")
        if not os.path.exists(path):
            print(f"Cat {cat}: not found, skipping ({path})")
            continue
        df = pd.read_csv(path)
        required = {"query_a", "query_b", "intent_equivalent", "cosine_similarity"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        df["category"] = cat  # trust the file name over any category column
        frames.append(df)
        print(f"Cat {cat}: {len(df)} rows")
    if not frames:
        raise SystemExit("No data loaded. Check the dataset folder path.")
    df = pd.concat(frames, ignore_index=True)
    df["ground_truth"] = df["intent_equivalent"].apply(
        lambda v: int(str(v).strip().lower() in ("1", "true", "yes", "1.0"))
    )
    df["cosine_sim"] = df["cosine_similarity"].astype(float)
    return df


def add_anchor_columns(df, extractor):
    overlaps, anchors_a, anchors_b = [], [], []
    n = len(df)
    for i, (qa, qb) in enumerate(zip(df["query_a"].astype(str), df["query_b"].astype(str))):
        a, b = get_anchors(qa, extractor), get_anchors(qb, extractor)
        overlaps.append(compute_anchor_similarity(a, b, extractor))
        anchors_a.append(str(sorted(a)))
        anchors_b.append(str(sorted(b)))
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  anchors: {i + 1}/{n}", end="\r")
    print()
    df["anchor_overlap"] = overlaps
    df["anchors_a"] = anchors_a
    df["anchors_b"] = anchors_b
    return df


# ═══════════════════════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════════════════════

def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def system_rows(name, threshold_desc, df, pred):
    """Per-category and overall rows for one system."""
    rows = []
    y = df["ground_truth"].to_numpy()
    for cat in CATEGORIES + ["Overall"]:
        mask = np.ones(len(df), bool) if cat == "Overall" else (df["category"] == cat).to_numpy()
        if mask.sum() == 0:
            continue
        tp, fp, fn, tn = confusion(y[mask], pred[mask])
        p, r, f = prf(tp, fp, fn)
        rows.append({
            "system": name, "threshold": threshold_desc, "category": cat,
            "n": int(mask.sum()), "hits": int(pred[mask].sum()),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": None if np.isnan(p) else p,
            "recall": None if np.isnan(r) else r,
            "f1": None if np.isnan(f) else f,
        })
    return rows


def paper_table(summary, systems_order):
    """Markdown table in the shape of Table I in the paper."""
    def get(system, cat, field):
        row = summary[(summary["system"] == system) & (summary["category"] == cat)]
        return None if row.empty else row.iloc[0][field]

    lines = [
        "| System | Threshold | Cat A hits | Cat B F1 | Cat C TN | Cat D FP | P | R | F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in systems_order:
        thr = summary[summary["system"] == s].iloc[0]["threshold"]
        n_a = get(s, "A", "n")
        lines.append(
            f"| {s} | {thr} "
            f"| {get(s, 'A', 'hits')}/{n_a if n_a is not None else '?'} "
            f"| {fmt(get(s, 'B', 'f1'))} "
            f"| {get(s, 'C', 'TN')} "
            f"| {get(s, 'D', 'FP')} "
            f"| {fmt(get(s, 'Overall', 'precision'))} "
            f"| {fmt(get(s, 'Overall', 'recall'))} "
            f"| {fmt(get(s, 'Overall', 'f1'))} |"
        )
    return "\n".join(lines)


def print_summary(summary, systems_order):
    print(f"\n{'=' * 96}")
    print(f"{'System':32s} {'Thr':>12s} {'CatA hits':>9s} {'CatD FP':>8s} "
          f"{'P':>7s} {'R':>7s} {'F1':>7s}")
    print("-" * 96)
    for s in systems_order:
        sub = summary[summary["system"] == s].set_index("category")
        thr = sub.iloc[0]["threshold"]
        a = f"{sub.loc['A', 'hits']}/{sub.loc['A', 'n']}" if "A" in sub.index else "-"
        d = f"{sub.loc['D', 'FP']}/{sub.loc['D', 'n']}" if "D" in sub.index else "-"
        o = sub.loc["Overall"]
        print(f"{s:32s} {str(thr):>12s} {a:>9s} {d:>8s} "
              f"{fmt(o['precision']):>7s} {fmt(o['recall']):>7s} {fmt(o['f1']):>7s}")
    print("=" * 96)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def run(args):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = os.path.join(
        "results", f"{args.dataset}_{args.extractor}_v5_a{args.alpha}_h{args.tau_h}_{timestamp}"
    )
    os.makedirs(results_dir, exist_ok=True)

    init_extractor(args.extractor)
    df = load_dataset(args.dataset)
    print(f"\nExtracting anchors with {args.extractor} ...")
    df = add_anchor_columns(df, args.extractor)

    y = df["ground_truth"].to_numpy()
    cos = df["cosine_sim"].to_numpy()
    strata = df["category"].to_numpy()
    agsc_score = combined_score(df["anchor_overlap"], cos, args.alpha, args.tau_a)
    df["combined_score"] = np.round(agsc_score, 4)

    folds = make_folds(strata, args.cv_folds, args.seed)
    base_cv_pred, base_cv_thr = cv_tuned_predictions(cos, y, folds)
    agsc_cv_pred, agsc_cv_thr = cv_tuned_predictions(agsc_score, y, folds)

    def thr_desc(ts):
        return f"CV {min(ts):.2f}-{max(ts):.2f}" if min(ts) != max(ts) else f"CV {ts[0]:.2f}"

    agsc_name = f"AGSC-{args.extractor.upper() if args.extractor == 'yake' else 'KeyBERT'}"
    systems = {
        f"GPTCache (legacy)": (f"{args.legacy_theta}", (cos >= args.legacy_theta).astype(int)),
        f"GPTCache (matched)": (f"{args.tau_h}", (cos >= args.tau_h).astype(int)),
        f"GPTCache (CV-tuned)": (thr_desc(base_cv_thr), base_cv_pred),
        f"{agsc_name}": (f"{args.tau_h}", (agsc_score >= args.tau_h).astype(int)),
        f"{agsc_name} (CV-tuned)": (thr_desc(agsc_cv_thr), agsc_cv_pred),
    }
    order = list(systems.keys())

    for name, (_, pred) in systems.items():
        col = "pred_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        df[col] = pred

    summary = pd.DataFrame(
        [row for name, (thr, pred) in systems.items() for row in system_rows(name, thr, df, pred)]
    )
    print_summary(summary, order)

    # Threshold-free ranking quality
    ranking = {
        "cosine_roc_auc": roc_auc(cos, y),
        "cosine_avg_precision": average_precision(cos, y),
        "agsc_roc_auc": roc_auc(agsc_score, y),
        "agsc_avg_precision": average_precision(agsc_score, y),
    }
    print("\nThreshold-free ranking quality (higher is better):")
    print(f"  ROC-AUC  cosine={fmt(ranking['cosine_roc_auc'])}  "
          f"AGSC={fmt(ranking['agsc_roc_auc'])}")
    print(f"  AvgPrec  cosine={fmt(ranking['cosine_avg_precision'])}  "
          f"AGSC={fmt(ranking['agsc_avg_precision'])}")

    # Paired bootstrap CIs
    ci = {}
    if args.bootstrap > 0:
        print(f"\nBootstrap ({args.bootstrap} resamples, paired, stratified by category):")
        pairs = {
            "matched (same threshold)": ("GPTCache (matched)", agsc_name),
            "CV-tuned vs CV-tuned": ("GPTCache (CV-tuned)", f"{agsc_name} (CV-tuned)"),
        }
        for label, (b, a) in pairs.items():
            res = bootstrap_compare(y, systems[b][1], systems[a][1], strata,
                                    args.bootstrap, args.seed)
            ci[label] = res
            lo, hi = res["f1_diff"]
            plo, phi = res["p_diff"]
            sig_f1 = "significant" if lo > 0 or hi < 0 else "not significant"
            sig_p = "significant" if plo > 0 or phi < 0 else "not significant"
            print(f"  {label}:")
            print(f"    F1  diff (AGSC - base) 95% CI [{lo:+.3f}, {hi:+.3f}]  -> {sig_f1}")
            print(f"    Prec diff (AGSC - base) 95% CI [{plo:+.3f}, {phi:+.3f}]  -> {sig_p}")

    # Optional alpha sweep (reuses cached anchor overlaps; no re-extraction)
    if args.alpha_sweep:
        print(f"\nAlpha sweep at tau_h={args.tau_h} (matched GPTCache at the same threshold):")
        mp, mr, mf = prf(*confusion(y, (cos >= args.tau_h).astype(int))[:3])
        print(f"  matched GPTCache: P={fmt(mp)} R={fmt(mr)} F1={fmt(mf)}")
        sweep_rows = []
        print(f"  {'alpha':>5s} {'P':>7s} {'R':>7s} {'F1':>7s} {'CatA hits':>9s} "
              f"{'CatD FP':>8s} {'F1 (CV-tuned)':>14s}")
        for a in np.round(np.arange(0.0, 1.0001, 0.1), 1):
            s = combined_score(df["anchor_overlap"], cos, a, args.tau_a)
            pred = (s >= args.tau_h).astype(int)
            p, r, f = prf(*confusion(y, pred)[:3])
            cv_pred, _ = cv_tuned_predictions(s, y, folds)
            f_cv = f1_fast(y, cv_pred)
            a_hits = int(pred[strata == "A"].sum())
            d_fp = int(pred[(strata == "D") & (y == 0)].sum())
            sweep_rows.append({"alpha": a, "precision": p, "recall": r, "f1": f,
                               "catA_hits": a_hits, "catD_FP": d_fp, "f1_cv_tuned": f_cv,
                               "roc_auc": roc_auc(s, y)})
            print(f"  {a:5.1f} {fmt(p):>7s} {fmt(r):>7s} {fmt(f):>7s} "
                  f"{a_hits:>9d} {d_fp:>8d} {fmt(f_cv):>14s}")
        pd.DataFrame(sweep_rows).to_csv(os.path.join(results_dir, "alpha_sweep.csv"), index=False)

    # Per-category anchor overlap table (Table II)
    overlap_tbl = df.groupby("category").agg(
        n=("ground_truth", "size"),
        avg_cosine=("cosine_sim", "mean"),
        avg_anchor_sim=("anchor_overlap", "mean"),
    ).round(3)
    print("\nAnchor overlap by category:")
    print(overlap_tbl.to_string())

    # Save everything
    df.to_csv(os.path.join(results_dir, "all_results.csv"), index=False)
    summary.round(4).to_csv(os.path.join(results_dir, "summary.csv"), index=False)
    overlap_tbl.to_csv(os.path.join(results_dir, "anchor_overlap_by_category.csv"))
    md = paper_table(summary, order)
    with open(os.path.join(results_dir, "paper_table.md"), "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    with open(os.path.join(results_dir, "run_config.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "dataset": args.dataset, "extractor": args.extractor,
            "alpha": args.alpha, "tau_a": args.tau_a, "tau_h": args.tau_h,
            "legacy_theta": args.legacy_theta, "cv_folds": args.cv_folds,
            "bootstrap": args.bootstrap, "seed": args.seed,
            "cv_thresholds": {"gptcache": base_cv_thr, "agsc": agsc_cv_thr},
            "ranking": ranking, "bootstrap_ci": ci,
            "n_pairs": int(len(df)),
        }, fh, indent=2)

    print(f"\nPaper table (also saved to paper_table.md):\n{md}")
    print(f"\nSaved to: {results_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="AGSC evaluation v5 (matched-threshold baselines)")
    p.add_argument("dataset", help="folder name under datasets/")
    p.add_argument("--extractor", choices=["yake", "keybert", "simple"], default="yake")
    p.add_argument("--alpha", type=float, default=0.5, help="anchor weight in combined score")
    p.add_argument("--tau-a", type=float, default=0.0, help="Stage-1 anchor gate (0 = off)")
    p.add_argument("--tau-h", type=float, default=0.5,
                   help="AGSC hit threshold; also used for the matched GPTCache baseline")
    p.add_argument("--legacy-theta", type=float, default=0.7,
                   help="GPTCache threshold used in the submitted paper")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=1000, help="0 to skip")
    p.add_argument("--alpha-sweep", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())