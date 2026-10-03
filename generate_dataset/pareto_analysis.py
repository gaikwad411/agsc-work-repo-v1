"""
Phase 5 — Pareto frontier (Cat-D FP-rate vs Cat-A recall), the empirical
embedding-only false-positive floor, and a KeyBERT-vs-NLI Cat-D error-overlap
table. Reuses results_master.csv (Phase 2, split="full", the comprehensive
356-config grid) rather than recomputing predictions.
"""
import numpy as np
import pandas as pd

import common_eval as ce

PARETO_OUT = "pareto_points.csv"
FLOOR_OUT = "embedding_only_floor.csv"
OVERLAP_OUT = "error_overlap_catD.csv"


def build_points(master):
    """One row per (method, config_id): cat_a_recall, cat_d_fp_rate."""
    full = master[master.split == "full"]
    a = full[full.category == "A"][["method", "config_id", "tau", "alpha", "tau_h", "tau_a", "recall"]].rename(columns={"recall": "cat_a_recall"})
    d = full[full.category == "D"][["method", "config_id", "FP", "TN"]].copy()
    d["cat_d_fp_rate"] = d["FP"] / (d["FP"] + d["TN"])
    pts = a.merge(d[["method", "config_id", "cat_d_fp_rate"]], on=["method", "config_id"], how="inner")
    return pts


def pareto_front(df, x_col, y_col, x_minimize=True, y_minimize=False):
    """Marks non-dominated points. x lower-is-better (unless x_minimize=False),
    y higher-is-better (unless y_minimize=True)."""
    pts = df[[x_col, y_col]].to_numpy(float)
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        xi, yi = pts[i]
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            xj, yj = pts[j]
            better_or_eq_x = (xj <= xi) if x_minimize else (xj >= xi)
            better_or_eq_y = (yj >= yi) if not y_minimize else (yj <= yi)
            strictly_better = (xj < xi if x_minimize else xj > xi) or (yj > yi if not y_minimize else yj < yi)
            if better_or_eq_x and better_or_eq_y and strictly_better:
                is_pareto[i] = False
                break
    return is_pareto


def main():
    cfg = ce.load_config()
    master = pd.read_csv("results_master.csv")
    pts = build_points(master)
    pts = pts.dropna(subset=["cat_a_recall", "cat_d_fp_rate"]).reset_index(drop=True)
    print(f"Total (method, config) points with defined Cat-A recall & Cat-D FP-rate: {len(pts)}")

    # ── 5.1 Pareto frontier over ALL methods/configs ─────────────────────
    pts["is_pareto_optimal"] = pareto_front(pts, "cat_d_fp_rate", "cat_a_recall", x_minimize=True, y_minimize=False)
    pts.sort_values(["is_pareto_optimal", "cat_d_fp_rate"], ascending=[False, True]).to_csv(PARETO_OUT, index=False)
    n_pareto = pts["is_pareto_optimal"].sum()
    print(f"\nWrote {PARETO_OUT} ({len(pts)} points, {n_pareto} on the Pareto frontier)")
    frontier = pts[pts.is_pareto_optimal].sort_values("cat_d_fp_rate")
    print(frontier[["method", "config_id", "cat_d_fp_rate", "cat_a_recall"]].to_string(index=False))

    # ── 5.2 Embedding-only (GPTCache-only) false-positive floor ──────────
    baseline = pts[pts.method == "gptcache"].sort_values("cat_a_recall")
    # floor(r) = min FP-rate achievable among baseline configs with recall >= r
    recall_grid = np.round(np.arange(0.0, 1.001, 0.01), 2)
    floor_rows = []
    for r in recall_grid:
        eligible = baseline[baseline.cat_a_recall >= r]
        floor_fp = eligible.cat_d_fp_rate.min() if len(eligible) else np.nan
        floor_rows.append({"recall_level": r, "embedding_only_floor_fp_rate": floor_fp})
    floor_df = pd.DataFrame(floor_rows)
    floor_df.to_csv(FLOOR_OUT, index=False)
    print(f"\nWrote {FLOOR_OUT}")

    def floor_at(r):
        eligible = baseline[baseline.cat_a_recall >= r]
        return eligible.cat_d_fp_rate.min() if len(eligible) else np.nan

    agsc = pts[pts.method.isin(["agsc_yake", "agsc_keybert"])].copy()
    agsc["floor_at_its_recall"] = agsc["cat_a_recall"].apply(floor_at)
    agsc["escapes_floor"] = agsc["cat_d_fp_rate"] < agsc["floor_at_its_recall"]
    n_escape = agsc["escapes_floor"].sum()
    print(f"\nAGSC configs strictly below the embedding-only floor at their own recall level: "
          f"{n_escape} / {len(agsc)}")
    if n_escape > 0:
        print(agsc[agsc.escapes_floor].sort_values("cat_d_fp_rate")[
            ["method", "config_id", "cat_a_recall", "cat_d_fp_rate", "floor_at_its_recall"]
        ].head(15).to_string(index=False))
    else:
        print("  -> NONE. No AGSC configuration (YAKE or KeyBERT, any alpha/tau_h/tau_a) achieves a")
        print("     lower Cat-D FP-rate than plain cosine-threshold GPTCache already achieves at the")
        print("     same Cat-A recall level. The anchor mechanism moves ALONG the embedding-only")
        print("     frontier (trading recall for robustness or vice versa) but does not push the")
        print("     frontier outward. This is the empirical basis for the paper's reframed headline:")
        print("     'no single signal is simultaneously fast and adversarially robust' — anchor choice")
        print("     is a lever on the existing frontier, not an escape from it.")

    # ── 5.3 Error overlap: AGSC-KeyBERT (tuned, min-FP) vs NLI on Cat-D ────
    tuned = pd.read_csv("tuned_operating_points.csv")
    kb_row = tuned[(tuned.method == "agsc_keybert") & (tuned.objective == "min_cat_d_fp_rate")].iloc[0]

    cache = pd.read_csv(cfg["paths"]["anchor_cache"]).reset_index(drop=True)
    val_df, test_df = ce.stratified_split(cache, seed=cfg["seed"], val_frac=cfg["split"]["val_frac"])
    test_mask = cache.index.isin(test_df.index)
    d_mask = (cache["category"] == "D").to_numpy() & test_mask

    overlap_kb = cache["overlap_keybert"].to_numpy(float)
    cosine = cache["cosine"].to_numpy(float)
    gate = overlap_kb >= kb_row.tau_a
    combined = kb_row.alpha * overlap_kb + (1 - kb_row.alpha) * cosine
    kb_pred = np.where(gate, (combined >= kb_row.tau_h).astype(int), 0)

    nli_raw = pd.read_csv("scores_nli_deberta-s.csv")
    nli_joined = cache[["query_a", "query_b", "category"]].merge(
        nli_raw[["query_a", "query_b", "category", "prob_entailment", "prob_contradiction", "prob_neutral"]],
        on=["query_a", "query_b", "category"], how="left")
    probs = nli_joined[["prob_contradiction", "prob_entailment", "prob_neutral"]].to_numpy()
    winner = np.array(["contradiction", "entailment", "neutral"])[np.argmax(probs, axis=1)]
    nli_pred = (winner == "entailment").astype(int)

    kb_fp = (kb_pred[d_mask] == 1)   # ground truth is 0 for all Cat-D, so pred==1 is an FP
    nli_fp = (nli_pred[d_mask] == 1)

    both = int((kb_fp & nli_fp).sum())
    kb_only = int((kb_fp & ~nli_fp).sum())
    nli_only = int((~kb_fp & nli_fp).sum())
    neither = int((~kb_fp & ~nli_fp).sum())
    # Rows = KeyBERT outcome, columns = NLI outcome. The row/column labels must
    # match the cell order below: kb_only is "KeyBERT FP & NLI correct reject",
    # so it belongs in the KeyBERT-FP row / NLI-correct-reject column (and
    # nli_only the mirror of that). An earlier version had these two labels
    # transposed relative to the values, which made the KeyBERT-FP row sum to
    # 49 instead of 117 and contradicted the Cat-D FP-rates reported elsewhere.
    overlap_tbl = pd.DataFrame(
        [[both, kb_only], [nli_only, neither]],
        index=["KeyBERT: FP", "KeyBERT: correct reject"],
        columns=["NLI: FP", "NLI: correct reject"],
    )
    overlap_tbl.to_csv(OVERLAP_OUT)
    print(f"\nWrote {OVERLAP_OUT}  (Cat-D test pairs, n={int(d_mask.sum())})")
    print(overlap_tbl.to_string())
    print(f"\nShared false positives (both wrong): {both}/{int(d_mask.sum())}")
    print(f"KeyBERT-only false positives:         {kb_only}/{int(d_mask.sum())}")
    print(f"NLI-only false positives:              {nli_only}/{int(d_mask.sum())}")
    print(f"Neither wrong:                         {neither}/{int(d_mask.sum())}")
    if kb_only + nli_only + both > 0:
        pct_shared = both / (both + kb_only + nli_only) * 100
        print(f"\nInterpretation: of all Cat-D test pairs either method got wrong, "
              f"{pct_shared:.0f}% are wrong for BOTH methods.")
        print("A large shared-error set would suggest the two methods fail on the same underlying")
        print("hard adversarial pairs (a genuine dataset-difficulty signal); a small shared set plus")
        print("large KeyBERT-only set (expected here, since NLI's FP-rate is far lower) indicates NLI")
        print("resolves a specific class of adversarial pairs that similarity/overlap-based scoring")
        print("structurally cannot, motivating the cascade architecture proposed in the paper's Discussion.")


if __name__ == "__main__":
    main()
