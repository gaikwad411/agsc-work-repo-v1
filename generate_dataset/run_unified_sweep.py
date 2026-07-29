"""
Phase 2 — runs every method on ONE frozen protocol (config.yaml / PROTOCOL.md)
and writes a single tidy long-format results_master.csv, plus per-pair
predictions for every (method, config) so later phases (statistics, Pareto,
error-overlap) don't need to recompute anything.

Uses anchor_cache.csv (built once in Phase 0/1 by reusing evaluate_agsc_v4's
get_anchors / compute_anchor_similarity) so the alpha x tau_h x tau_a grid is
pure arithmetic — no re-extraction per grid point.
"""
import os
import numpy as np
import pandas as pd

import common_eval as ce

OUT_DIR = "."
PRED_DIR = "predictions"
os.makedirs(PRED_DIR, exist_ok=True)

RESULTS_MASTER = os.path.join(OUT_DIR, "results_master.csv")
ALL_CAT = "ALL"


def cat_id(f):
    """Format a float for filenames/config_ids without trailing zeros noise."""
    return f"{f:.2f}".rstrip("0").rstrip(".") if isinstance(f, float) else str(f)


def save_predictions(method, config_id, pair_id, category, y_true, y_pred, score):
    df = pd.DataFrame({
        "pair_id": pair_id, "category": category,
        "y_true": y_true, "y_pred": y_pred, "score": score,
    })
    safe = config_id.replace("/", "_")
    df.to_csv(os.path.join(PRED_DIR, f"{method}__{safe}.csv"), index=False)


def emit(method, config_id, y_true, y_pred, category, pair_id, score, **cfg_fields):
    """Writes overall (category=ALL) + per-category rows to results_master.csv
    and dumps the per-pair prediction file."""
    conf = ce.confusion_by_category(y_true, y_pred, category)
    overall = ce.binary_metrics(y_true, y_pred)
    ce.write_results_row(
        RESULTS_MASTER, method=method, config_id=config_id, split="full",
        category=ALL_CAT, **{k: overall[k] for k in ("TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1")},
        **cfg_fields,
    )
    for _, row in conf.iterrows():
        ce.write_results_row(
            RESULTS_MASTER, method=method, config_id=config_id, split="full",
            category=row["category"],
            TP=row["TP"], FP=row["FP"], FN=row["FN"], TN=row["TN"],
            accuracy=row["accuracy"], precision=row["precision"], recall=row["recall"], f1=row["f1"],
            **cfg_fields,
        )
    save_predictions(method, config_id, pair_id, category, y_true, y_pred, score)


def main():
    cfg = ce.load_config()
    ce.reset_results_file(RESULTS_MASTER)
    for f in os.listdir(PRED_DIR):
        os.remove(os.path.join(PRED_DIR, f))

    cache = pd.read_csv(cfg["paths"]["anchor_cache"])
    assert len(cache) == 800
    y_true_all = cache["label"].to_numpy(int)
    cats_all = cache["category"].to_numpy()
    pair_id_all = cache["pair_id"].to_numpy()
    cosine = cache["cosine"].to_numpy(float)
    overlap_yake = cache["overlap_yake"].to_numpy(float)
    overlap_kb = cache["overlap_keybert"].to_numpy(float)

    n_configs = 0

    # ── 1. GPTCache baseline — swept over tau (the comparability fix) ──────
    for tau in ce.grid(cfg["sweeps"]["gptcache"]["tau"]):
        y_pred = (cosine >= tau).astype(int)
        emit("gptcache", f"tau{cat_id(tau)}", y_true_all, y_pred, cats_all, pair_id_all,
             cosine, tau=tau, alpha=None, tau_h=None, tau_a=None, rule="cosine_threshold")
        n_configs += 1
    print(f"  GPTCache: {len(ce.grid(cfg['sweeps']['gptcache']['tau']))} configs")

    # ── 2 & 3. AGSC-YAKE / AGSC-KeyBERT — alpha x tau_h x tau_a grid ────────
    for method, overlap, sweep_key in [
        ("agsc_yake", overlap_yake, "agsc_yake"),
        ("agsc_keybert", overlap_kb, "agsc_keybert"),
    ]:
        sweep = cfg["sweeps"][sweep_key]
        count = 0
        for tau_a in sweep["tau_a"]:
            gate = overlap >= tau_a
            for alpha in ce.grid(sweep["alpha"]):
                combined = alpha * overlap + (1 - alpha) * cosine
                for tau_h in ce.grid(sweep["tau_h"]):
                    hit = (combined >= tau_h).astype(int)
                    y_pred = np.where(gate, hit, 0)
                    config_id = f"a{cat_id(alpha)}_th{cat_id(tau_h)}_ta{cat_id(tau_a)}"
                    emit(method, config_id, y_true_all, y_pred, cats_all, pair_id_all,
                         combined, tau=None, alpha=alpha, tau_h=tau_h, tau_a=tau_a,
                         rule="alpha_combined")
                    count += 1
        print(f"  {method}: {count} configs")
        n_configs += count

    # ── 4. NLI — single frozen reference point (reused cached probabilities) ─
    nli_cfg = cfg["reference_points"]["nli"]
    nli_raw = pd.read_csv(nli_cfg["cache_file"])
    nli_joined = cache[["pair_id", "query_a", "query_b", "category"]].merge(
        nli_raw[["query_a", "query_b", "category", "prob_entailment", "prob_contradiction", "prob_neutral"]],
        on=["query_a", "query_b", "category"], how="left", validate="one_to_one",
    )
    assert nli_joined["prob_entailment"].notna().all(), "NLI cache join incomplete"
    probs = nli_joined[["prob_contradiction", "prob_entailment", "prob_neutral"]].to_numpy()
    winner = np.array(["contradiction", "entailment", "neutral"])[np.argmax(probs, axis=1)]
    y_pred_nli = (winner == "entailment").astype(int)  # strict rule, frozen
    emit("nli", "deberta-s_strict", y_true_all, y_pred_nli, cats_all, pair_id_all,
         nli_joined["prob_entailment"].to_numpy(),
         tau=None, alpha=None, tau_h=None, tau_a=None, rule="strict_entailment")
    print("  NLI: 1 reference config (reused scores_nli_deberta-s.csv)")
    n_configs += 1

    # ── 5. Local LLM — single frozen reference point (reused cached predictions)
    llm_cfg = cfg["reference_points"]["local_llm"]
    llm_raw = pd.read_csv(llm_cfg["cache_file"])
    llm_joined = cache[["pair_id", "query_a", "query_b", "category"]].merge(
        llm_raw[["query_a", "query_b", "category", "llm_pred"]],
        on=["query_a", "query_b", "category"], how="left", validate="one_to_one",
    )
    assert llm_joined["llm_pred"].notna().all(), "LLM cache join incomplete"
    y_pred_llm = llm_joined["llm_pred"].to_numpy(int)
    emit("llm", "gemma2_2b_zeroshot", y_true_all, y_pred_llm, cats_all, pair_id_all,
         y_pred_llm.astype(float),
         tau=None, alpha=None, tau_h=None, tau_a=None, rule="zero_shot_yesno")
    print("  LLM: 1 reference config (reused scores_llm_gemma2_2b.csv)")
    n_configs += 1

    print(f"\nTotal configs: {n_configs}")
    master = pd.read_csv(RESULTS_MASTER)
    print(f"results_master.csv: {len(master)} rows")
    print(f"predictions/: {len(os.listdir(PRED_DIR))} files")


if __name__ == "__main__":
    main()
