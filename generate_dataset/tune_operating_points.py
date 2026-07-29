"""
Phase 3 — tune each swept method's thresholds on the validation split,
report the chosen configuration's numbers on the held-out test split.
Full-800 (in-sample) numbers from Phase 2 (split="full") are left untouched
in results_master.csv for continuity; this script ADDS split="val"/"test"
rows for the selected configs (and, for comparability, the untuned
reference points NLI/LLM evaluated on the same val/test folds) and writes
a compact tuned_operating_points.csv.
"""
import numpy as np
import pandas as pd

import common_eval as ce
from run_unified_sweep import cat_id, RESULTS_MASTER, ALL_CAT

TUNED_OUT = "tuned_operating_points.csv"


def metrics_on_mask(y_true, y_pred, cats, mask):
    """Overall metrics + Cat-D FP-rate + Cat-A recall, restricted to mask."""
    yt, yp, ct = y_true[mask], y_pred[mask], cats[mask]
    overall = ce.binary_metrics(yt, yp)
    d_mask = ct == "D"
    a_mask = ct == "A"
    d_fp_rate = ce.binary_metrics(yt[d_mask], yp[d_mask])["fp_rate"] if d_mask.any() else float("nan")
    a_recall = ce.binary_metrics(yt[a_mask], yp[a_mask])["recall"] if a_mask.any() else float("nan")
    overall["cat_d_fp_rate"] = d_fp_rate
    overall["cat_a_recall"] = a_recall
    return overall


def append_split_rows(method, config_id, y_true, y_pred, cats, pair_id, score, split, **cfg_fields):
    conf = ce.confusion_by_category(y_true, y_pred, cats)
    overall = ce.binary_metrics(y_true, y_pred)
    ce.write_results_row(RESULTS_MASTER, method=method, config_id=config_id, split=split,
                          category=ALL_CAT,
                          **{k: overall[k] for k in ("TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1")},
                          **cfg_fields)
    for _, row in conf.iterrows():
        ce.write_results_row(RESULTS_MASTER, method=method, config_id=config_id, split=split,
                              category=row["category"], TP=row["TP"], FP=row["FP"], FN=row["FN"], TN=row["TN"],
                              accuracy=row["accuracy"], precision=row["precision"], recall=row["recall"], f1=row["f1"],
                              **cfg_fields)


def tune_method(name, sweep_cfg, overlap, cosine, y_true, cats, val_mask, test_mask,
                 pair_id, recall_floor, grid_kind):
    """grid_kind: 'gptcache' (tau only) or 'agsc' (alpha x tau_h x tau_a)."""
    candidates = []  # (config_id, params dict, val metrics, y_pred_full)

    if grid_kind == "gptcache":
        for tau in ce.grid(sweep_cfg["tau"]):
            y_pred = (cosine >= tau).astype(int)
            params = {"tau": tau, "alpha": None, "tau_h": None, "tau_a": None}
            candidates.append((f"tau{cat_id(tau)}", params, y_pred))
    else:
        for tau_a in sweep_cfg["tau_a"]:
            gate = overlap >= tau_a
            for alpha in ce.grid(sweep_cfg["alpha"]):
                combined = alpha * overlap + (1 - alpha) * cosine
                for tau_h in ce.grid(sweep_cfg["tau_h"]):
                    hit = (combined >= tau_h).astype(int)
                    y_pred = np.where(gate, hit, 0)
                    params = {"tau": None, "alpha": alpha, "tau_h": tau_h, "tau_a": tau_a}
                    candidates.append((f"a{cat_id(alpha)}_th{cat_id(tau_h)}_ta{cat_id(tau_a)}", params, y_pred))

    # Evaluate every candidate on VAL only
    scored = []
    for config_id, params, y_pred in candidates:
        m = metrics_on_mask(y_true, y_pred, cats, val_mask)
        scored.append((config_id, params, y_pred, m))

    # Objective 1: max F1 on val
    best_f1 = max(scored, key=lambda t: (t[3]["f1"] if not np.isnan(t[3]["f1"]) else -1))

    # Objective 2: min Cat-D FP-rate on val, subject to recall >= floor
    eligible = [t for t in scored if not np.isnan(t[3]["recall"]) and t[3]["recall"] >= recall_floor]
    if eligible:
        best_fp = min(eligible, key=lambda t: (t[3]["cat_d_fp_rate"] if not np.isnan(t[3]["cat_d_fp_rate"]) else 1.0))
    else:
        # no config clears the recall floor on val — fall back to closest recall, flag it
        best_fp = max(scored, key=lambda t: (t[3]["recall"] if not np.isnan(t[3]["recall"]) else -1))
        print(f"  [WARN] {name}: no config reached recall>={recall_floor} on val; "
              f"falling back to max-recall config ({best_fp[3]['recall']:.3f}) for objective_2")

    rows = []
    for objective, (config_id, params, y_pred, val_m) in [("max_f1", best_f1), ("min_cat_d_fp_rate", best_fp)]:
        test_m = metrics_on_mask(y_true, y_pred, cats, test_mask)
        append_split_rows(name, config_id, y_true[val_mask], y_pred[val_mask], cats[val_mask],
                           pair_id[val_mask], cosine[val_mask], "val", **params, rule=f"tuned_{objective}")
        append_split_rows(name, config_id, y_true[test_mask], y_pred[test_mask], cats[test_mask],
                           pair_id[test_mask], cosine[test_mask], "test", **params, rule=f"tuned_{objective}")
        rows.append({
            "method": name, "objective": objective, "config_id": config_id, **params,
            "val_precision": val_m["precision"], "val_recall": val_m["recall"], "val_f1": val_m["f1"],
            "val_cat_d_fp_rate": val_m["cat_d_fp_rate"], "val_cat_a_recall": val_m["cat_a_recall"],
            "test_precision": test_m["precision"], "test_recall": test_m["recall"], "test_f1": test_m["f1"],
            "test_cat_d_fp_rate": test_m["cat_d_fp_rate"], "test_cat_a_recall": test_m["cat_a_recall"],
            "n_val": int(val_mask.sum()), "n_test": int(test_mask.sum()),
        })
    return rows


def main():
    cfg = ce.load_config()
    cache = pd.read_csv(cfg["paths"]["anchor_cache"]).reset_index(drop=True)

    val_df, test_df = ce.stratified_split(cache, seed=cfg["seed"], val_frac=cfg["split"]["val_frac"])
    val_mask = cache.index.isin(val_df.index)
    test_mask = cache.index.isin(test_df.index)
    print(f"val={val_mask.sum()} test={test_mask.sum()} (of {len(cache)})")

    y_true = cache["label"].to_numpy(int)
    cats = cache["category"].to_numpy()
    pair_id = cache["pair_id"].to_numpy()
    cosine = cache["cosine"].to_numpy(float)
    overlap_yake = cache["overlap_yake"].to_numpy(float)
    overlap_kb = cache["overlap_keybert"].to_numpy(float)
    recall_floor = cfg["tuning"]["objective_2_recall_floor"]

    all_rows = []
    all_rows += tune_method("gptcache", cfg["sweeps"]["gptcache"], None, cosine, y_true, cats,
                             val_mask, test_mask, pair_id, recall_floor, "gptcache")
    all_rows += tune_method("agsc_yake", cfg["sweeps"]["agsc_yake"], overlap_yake, cosine, y_true, cats,
                             val_mask, test_mask, pair_id, recall_floor, "agsc")
    all_rows += tune_method("agsc_keybert", cfg["sweeps"]["agsc_keybert"], overlap_kb, cosine, y_true, cats,
                             val_mask, test_mask, pair_id, recall_floor, "agsc")

    # Reference points (NOT tuned) — evaluate the single frozen prediction on
    # the same val/test folds for apples-to-apples reporting in the paper.
    for name, cache_file, pred_col in [
        ("nli", cfg["reference_points"]["nli"]["cache_file"], None),
        ("llm", cfg["reference_points"]["local_llm"]["cache_file"], "llm_pred"),
    ]:
        raw = pd.read_csv(cache_file)
        joined = cache[["pair_id", "query_a", "query_b", "category"]].merge(raw, on=["query_a", "query_b", "category"], how="left")
        if name == "nli":
            probs = joined[["prob_contradiction", "prob_entailment", "prob_neutral"]].to_numpy()
            winner = np.array(["contradiction", "entailment", "neutral"])[np.argmax(probs, axis=1)]
            y_pred = (winner == "entailment").astype(int)
        else:
            y_pred = joined["llm_pred"].to_numpy(int)
        row = {"method": name, "objective": "reference_point", "config_id": "reference",
               "tau": None, "alpha": None, "tau_h": None, "tau_a": None}
        for split_name, mask in [("val", val_mask), ("test", test_mask)]:
            append_split_rows(name, "reference", y_true[mask], y_pred[mask], cats[mask], pair_id[mask],
                               y_pred[mask].astype(float), split_name,
                               tau=None, alpha=None, tau_h=None, tau_a=None, rule="reference_point")
            m = metrics_on_mask(y_true, y_pred, cats, mask)
            row.update({
                f"{split_name}_precision": m["precision"], f"{split_name}_recall": m["recall"],
                f"{split_name}_f1": m["f1"], f"{split_name}_cat_d_fp_rate": m["cat_d_fp_rate"],
                f"{split_name}_cat_a_recall": m["cat_a_recall"], f"n_{split_name}": int(mask.sum()),
            })
        all_rows.append(row)

    out = pd.DataFrame(all_rows)
    out.to_csv(TUNED_OUT, index=False)
    print(f"\nWrote {TUNED_OUT} ({len(out)} rows)")
    print(out[["method", "objective", "config_id", "test_precision", "test_recall", "test_f1", "test_cat_d_fp_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
