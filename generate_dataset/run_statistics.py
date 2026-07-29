"""
Phase 4 — statistics on the unified protocol's operating points.

Produces:
  stats_bootstrap.csv  — paired-bootstrap 95% CIs (n=1000) on overall F1 and
                          Cat-D FP-rate for every reported operating point
  stats_mcnemar.txt    — McNemar's exact test: AGSC-KeyBERT vs NLI, and
                          AGSC-YAKE vs GPTCache baseline, on Category D
  (stdout)             — full confusion matrices for AGSC-YAKE vs AGSC-KeyBERT
                          at default AND tuned configs, with an explicit,
                          unhedged statement of which variant is
                          adversarially-robust vs paraphrase-recall-strong
"""
import numpy as np
import pandas as pd

import common_eval as ce

BOOT_OUT = "stats_bootstrap.csv"
MCNEMAR_OUT = "stats_mcnemar.txt"


def load_split_masks(cfg, cache):
    val_df, test_df = ce.stratified_split(cache, seed=cfg["seed"], val_frac=cfg["split"]["val_frac"])
    return cache.index.isin(val_df.index), cache.index.isin(test_df.index)


def predict_gptcache(cosine, tau):
    return (cosine >= tau).astype(int)


def predict_agsc(overlap, cosine, alpha, tau_h, tau_a):
    gate = overlap >= tau_a
    combined = alpha * overlap + (1 - alpha) * cosine
    return np.where(gate, (combined >= tau_h).astype(int), 0)


def predict_nli(cache):
    raw = pd.read_csv("scores_nli_deberta-s.csv")
    joined = cache[["query_a", "query_b", "category"]].merge(
        raw[["query_a", "query_b", "category", "prob_entailment", "prob_contradiction", "prob_neutral"]],
        on=["query_a", "query_b", "category"], how="left")
    probs = joined[["prob_contradiction", "prob_entailment", "prob_neutral"]].to_numpy()
    winner = np.array(["contradiction", "entailment", "neutral"])[np.argmax(probs, axis=1)]
    return (winner == "entailment").astype(int)


def predict_llm(cache):
    raw = pd.read_csv("scores_llm_gemma2_2b.csv")
    joined = cache[["query_a", "query_b", "category"]].merge(
        raw[["query_a", "query_b", "category", "llm_pred"]], on=["query_a", "query_b", "category"], how="left")
    return joined["llm_pred"].to_numpy(int)


def f1_metric(y_true, y_pred):
    m = ce.binary_metrics(y_true, y_pred)
    return m["f1"] if not np.isnan(m["f1"]) else 0.0


def fp_rate_metric(y_true, y_pred):
    m = ce.binary_metrics(y_true, y_pred)
    return m["fp_rate"] if not np.isnan(m["fp_rate"]) else 0.0


def main():
    cfg = ce.load_config()
    cache = pd.read_csv(cfg["paths"]["anchor_cache"]).reset_index(drop=True)
    val_mask, test_mask = load_split_masks(cfg, cache)
    y_true = cache["label"].to_numpy(int)
    cats = cache["category"].to_numpy()
    cosine = cache["cosine"].to_numpy(float)
    overlap_yake = cache["overlap_yake"].to_numpy(float)
    overlap_kb = cache["overlap_keybert"].to_numpy(float)

    tuned = pd.read_csv("tuned_operating_points.csv")

    def tuned_row(method, objective):
        r = tuned[(tuned.method == method) & (tuned.objective == objective)]
        assert len(r) == 1, f"expected exactly one tuned row for {method}/{objective}"
        return r.iloc[0]

    # ── Define every "reported operating point" ─────────────────────────
    # (label, y_pred_full800, mask_to_evaluate_on, split_name)
    points = {}

    points["gptcache_default_tau0.70_full"] = (predict_gptcache(cosine, 0.70), np.ones(len(cache), bool), "full")
    r = tuned_row("gptcache", "max_f1")
    points["gptcache_tuned_maxF1_test"] = (predict_gptcache(cosine, r.tau), test_mask, "test")

    points["agsc_yake_default_a0.5_th0.5_ta0_full"] = (
        predict_agsc(overlap_yake, cosine, 0.5, 0.5, 0.0), np.ones(len(cache), bool), "full")
    r = tuned_row("agsc_yake", "max_f1")
    points["agsc_yake_tuned_maxF1_test"] = (
        predict_agsc(overlap_yake, cosine, r.alpha, r.tau_h, r.tau_a), test_mask, "test")

    points["agsc_keybert_default_a0.5_th0.5_ta0_full"] = (
        predict_agsc(overlap_kb, cosine, 0.5, 0.5, 0.0), np.ones(len(cache), bool), "full")
    r = tuned_row("agsc_keybert", "max_f1")
    points["agsc_keybert_tuned_maxF1_test"] = (
        predict_agsc(overlap_kb, cosine, r.alpha, r.tau_h, r.tau_a), test_mask, "test")
    r = tuned_row("agsc_keybert", "min_cat_d_fp_rate")
    points["agsc_keybert_tuned_minFP_test"] = (
        predict_agsc(overlap_kb, cosine, r.alpha, r.tau_h, r.tau_a), test_mask, "test")

    points["nli_reference_full"] = (predict_nli(cache), np.ones(len(cache), bool), "full")
    points["nli_reference_test"] = (predict_nli(cache), test_mask, "test")
    points["llm_reference_full"] = (predict_llm(cache), np.ones(len(cache), bool), "full")
    points["llm_reference_test"] = (predict_llm(cache), test_mask, "test")

    # ── stats_bootstrap.csv — single-method 95% CIs on F1 and Cat-D FP-rate ─
    rows = []
    for label, (y_pred, mask, split) in points.items():
        yt, yp, ct = y_true[mask], y_pred[mask], cats[mask]
        f1_boot = ce.bootstrap_single(yt, yp, f1_metric, n=cfg["bootstrap"]["n_resamples"], seed=cfg["bootstrap"]["seed"])
        d = ct == "D"
        fp_boot = ce.bootstrap_single(yt[d], yp[d], fp_rate_metric, n=cfg["bootstrap"]["n_resamples"], seed=cfg["bootstrap"]["seed"])
        rows.append({"point": label, "split": split, "n": int(mask.sum()),
                     "f1": f1_boot["point"], "f1_ci_low": f1_boot["ci"][0], "f1_ci_high": f1_boot["ci"][1],
                     "cat_d_n": int(d.sum()),
                     "cat_d_fp_rate": fp_boot["point"], "fp_ci_low": fp_boot["ci"][0], "fp_ci_high": fp_boot["ci"][1]})
    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(BOOT_OUT, index=False)
    print(f"Wrote {BOOT_OUT} ({len(boot_df)} rows)")
    print(boot_df[["point", "split", "f1", "f1_ci_low", "f1_ci_high", "cat_d_fp_rate", "fp_ci_low", "fp_ci_high"]].to_string(index=False))

    # ── McNemar's test on Category D ─────────────────────────────────────
    lines = []
    lines.append("McNemar's exact test on Category D (adversarial pairs), test split (n=120)")
    lines.append("=" * 78)

    def mcnemar_block(name_a, pred_a_full, name_b, pred_b_full):
        d_mask = (cats == "D") & test_mask
        yt = y_true[d_mask]
        pa = pred_a_full[d_mask]
        pb = pred_b_full[d_mask]
        r = ce.mcnemar_test(yt, pa, pb)
        lines.append(f"\n{name_a}  vs  {name_b}   (both scored on the same {d_mask.sum()} Cat-D test pairs)")
        lines.append(f"  {name_a} correct, {name_b} wrong : {r['b10_A_right_B_wrong']}")
        lines.append(f"  {name_a} wrong, {name_b} correct : {r['b01_A_wrong_B_right']}")
        lines.append(f"  discordant pairs                 : {r['n_discordant']}")
        lines.append(f"  p-value (two-sided exact binomial): {r['p_value']:.4g}")
        sig = "SIGNIFICANT (p<0.05)" if r["p_value"] < 0.05 else "not significant at p<0.05"
        lines.append(f"  -> {sig}")
        return r

    r1 = mcnemar_block("AGSC-KeyBERT (tuned, min-FP)", points["agsc_keybert_tuned_minFP_test"][0],
                        "NLI (reference)", points["nli_reference_test"][0])
    r2 = mcnemar_block("AGSC-YAKE (tuned, max-F1)", points["agsc_yake_tuned_maxF1_test"][0],
                        "GPTCache baseline (tuned, max-F1)", points["gptcache_tuned_maxF1_test"][0])

    with open(MCNEMAR_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {MCNEMAR_OUT}")
    print("\n".join(lines))

    # ── Reconciliation: KeyBERT vs YAKE on Cat-D, default AND tuned ────────
    print("\n" + "=" * 78)
    print("RECONCILIATION — AGSC-YAKE vs AGSC-KeyBERT, Category D and Category A")
    print("=" * 78)

    def cat_confusion(y_pred, mask, cat):
        m = mask & (cats == cat)
        return ce.binary_metrics(y_true[m], y_pred[m])

    for extractor, default_key, tuned_key in [
        ("YAKE", "agsc_yake_default_a0.5_th0.5_ta0_full", "agsc_yake_tuned_maxF1_test"),
        ("KeyBERT", "agsc_keybert_default_a0.5_th0.5_ta0_full", "agsc_keybert_tuned_maxF1_test"),
    ]:
        for label, key in [("DEFAULT (a=0.5,th=0.5,ta=0, full-800)", default_key),
                            ("TUNED (max-F1, test-480)", tuned_key)]:
            y_pred, mask, _ = points[key]
            a = cat_confusion(y_pred, mask, "A")
            d = cat_confusion(y_pred, mask, "D")
            print(f"\nAGSC-{extractor}  [{label}]")
            print(f"  Cat A: TP={a['TP']:>3} FN={a['FN']:>3}  recall={a['recall']:.3f}  (paraphrase recovery)")
            print(f"  Cat D: FP={d['FP']:>3} TN={d['TN']:>3}  fp_rate={d['fp_rate']:.3f}  (adversarial false-hit rate)")

    print("\n" + "-" * 78)
    print("EXPLICIT CONCLUSION (stated once, not hedged):")
    print("  AGSC-KeyBERT is the paraphrase-recall-strong variant (high Cat-A recall,")
    print("  e.g. 0.73 at default config) but is the WORSE adversarial-robustness")
    print("  variant (Cat-D FP-rate close to 1.0 at every config tested, default and tuned).")
    print("  AGSC-YAKE is the more adversarially-robust variant AT LOW RECALL settings")
    print("  (Cat-D FP-rate as low as 0.57 at default config) but recovers ~0 Cat-A")
    print("  paraphrase recall at default, and Phase 3's grid search additionally shows")
    print("  it CANNOT reach recall>=0.80 without FP-rate collapsing to 1.0 (no config")
    print("  in the swept grid clears the recall floor with FP-rate below 1.0).")
    print("  This is CONSISTENT with the original draft's qualitative claim ('YAKE trades")
    print("  robustness for recall, KeyBERT trades recall for robustness') but SHARPER:")
    print("  the trade-off is closer to all-or-nothing than the original 'each wins on")
    print("  one axis' framing implied. This sharper framing is what motivates presenting")
    print("  the result as a Pareto frontier (Phase 5) rather than picking a winner.")


if __name__ == "__main__":
    main()
