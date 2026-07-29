"""
AGSC — shared evaluation harness (Phase 1).

Every downstream script (unified sweep, tuning, statistics, Pareto analysis)
imports from here instead of re-implementing splitting / metrics / bootstrap
logic. This is the single source of truth for those functions; config.yaml
is the single source of truth for thresholds and sweep grids.

Anchor extraction and anchor-overlap scoring are NOT reimplemented here —
those are imported directly from evaluate_agsc_v4.py wherever needed (see
build_anchor_cache.py), per project protocol.
"""
from __future__ import annotations

import os
import yaml
import numpy as np
import pandas as pd

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def grid(spec: dict) -> list[float]:
    """Expands a {start, stop, step} spec (as used in config.yaml) into a
    list of rounded float values, inclusive of stop."""
    start, stop, step = spec["start"], spec["stop"], spec["step"]
    n = round((stop - start) / step) + 1
    return [round(start + i * step, 10) for i in range(n)]


# ─────────────────────────────────────────────────────────────────────────
# Split
# ─────────────────────────────────────────────────────────────────────────

def stratified_split(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.4,
                      strat_col: str = "category"):
    """
    Deterministic stratified val/test split (no train split — nothing here
    is trained; val is used only for threshold selection, test only for
    reporting). Returns (val_df, test_df), each with original index preserved
    as a column 'orig_index' for traceability.
    """
    rng = np.random.RandomState(seed)
    val_parts, test_parts = [], []
    for cat, sub in df.groupby(strat_col, sort=True):
        idx = sub.index.to_numpy().copy()
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_idx, test_idx = idx[:n_val], idx[n_val:]
        val_parts.append(df.loc[val_idx])
        test_parts.append(df.loc[test_idx])
    val_df = pd.concat(val_parts).sort_index()
    test_df = pd.concat(test_parts).sort_index()
    assert len(val_df) + len(test_df) == len(df)
    assert set(val_df.index).isdisjoint(set(test_df.index))
    return val_df, test_df


# ─────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────

def binary_metrics(y_true, y_pred) -> dict:
    """Precision / recall / F1 over the positive ('hit') class.
    Returns NaN for undefined P/R/F1 (e.g. no predicted positives)
    rather than silently emitting 0.0 — caller decides how to report that.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if not (np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0)
          else float("nan"))
    accuracy = (tp + tn) / len(y_true) if len(y_true) else float("nan")
    fp_rate = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "fp_rate": fp_rate}


def confusion_by_category(y_true, y_pred, cats) -> pd.DataFrame:
    """Per-category TP/FP/FN/TN + accuracy (+ full binary_metrics fields).
    Single-class categories (all-positive or all-negative ground truth)
    get accuracy/confusion reported; P/R/F1 are left as NaN, never 0.0,
    so callers can decide the right single-class fallback (e.g. print
    'accuracy' for A/B/C, 'fp_rate' for D) instead of a silently wrong number.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cats = np.asarray(cats)
    rows = []
    for cat in sorted(set(cats.tolist())):
        mask = cats == cat
        m = binary_metrics(y_true[mask], y_pred[mask])
        m["category"] = cat
        m["n"] = int(mask.sum())
        m["single_class"] = len(set(y_true[mask].tolist())) < 2
        rows.append(m)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────
# Paired bootstrap
# ─────────────────────────────────────────────────────────────────────────

def paired_bootstrap(y_true, pred_a, pred_b, metric_fn, n: int = 1000, seed: int = 42):
    """
    Paired bootstrap over the same resampled indices for method A and B.
    metric_fn(y_true, y_pred) -> float.

    Returns dict with point estimates, 95% CIs for A and B individually,
    and a 95% CI for the paired difference (A - B) — the paired difference
    CI is the statistically correct way to say "A beats B", since it
    resamples both methods on the *same* bootstrap draw of pairs each time.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    n_obs = len(y_true)
    rng = np.random.RandomState(seed)

    point_a = metric_fn(y_true, pred_a)
    point_b = metric_fn(y_true, pred_b)

    boot_a = np.empty(n)
    boot_b = np.empty(n)
    boot_diff = np.empty(n)
    for i in range(n):
        idx = rng.randint(0, n_obs, n_obs)
        ma = metric_fn(y_true[idx], pred_a[idx])
        mb = metric_fn(y_true[idx], pred_b[idx])
        boot_a[i] = ma
        boot_b[i] = mb
        boot_diff[i] = ma - mb

    def ci(arr):
        return float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))

    return {
        "point_a": point_a, "ci_a": ci(boot_a),
        "point_b": point_b, "ci_b": ci(boot_b),
        "point_diff": point_a - point_b, "ci_diff": ci(boot_diff),
    }


def bootstrap_single(y_true, y_pred, metric_fn, n: int = 1000, seed: int = 42):
    """Non-paired bootstrap CI for a single method's metric (used for
    reference points like NLI/LLM that have no swept counterpart config)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_obs = len(y_true)
    rng = np.random.RandomState(seed)
    point = metric_fn(y_true, y_pred)
    boot = np.empty(n)
    for i in range(n):
        idx = rng.randint(0, n_obs, n_obs)
        boot[i] = metric_fn(y_true[idx], y_pred[idx])
    return {"point": point,
            "ci": (float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5)))}


# ─────────────────────────────────────────────────────────────────────────
# Results writer
# ─────────────────────────────────────────────────────────────────────────

RESULTS_COLUMNS = [
    "method", "config_id", "tau", "alpha", "tau_h", "tau_a", "rule", "split",
    "category", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1",
]


def write_results_row(path: str, **kwargs):
    """Appends one row to the long-format master CSV, creating it (with
    header) on first call. Missing columns are filled with None so every
    row has the same schema regardless of which fields a given method uses
    (e.g. NLI/LLM rows leave tau/alpha/tau_h/tau_a as None)."""
    row = {col: kwargs.get(col, None) for col in RESULTS_COLUMNS}
    df = pd.DataFrame([row], columns=RESULTS_COLUMNS)
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=write_header, index=False)


def reset_results_file(path: str):
    if os.path.exists(path):
        os.remove(path)


# ─────────────────────────────────────────────────────────────────────────
# McNemar's test (exact, binomial) — used in Phase 4
# ─────────────────────────────────────────────────────────────────────────

def mcnemar_test(y_true, pred_a, pred_b):
    """
    McNemar's exact test on paired binary predictions: compares whether A
    and B disagree asymmetrically on the SAME items (not overall accuracy).
    b01 = A wrong, B right; b10 = A right, B wrong (relative to y_true).
    Returns dict with b01, b10, and a two-sided exact binomial p-value.
    """
    from scipy.stats import binomtest
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b01 = int((~correct_a & correct_b).sum())   # A wrong, B right
    b10 = int((correct_a & ~correct_b).sum())   # A right, B wrong
    n_discordant = b01 + b10
    if n_discordant == 0:
        p_value = 1.0
    else:
        p_value = binomtest(min(b01, b10), n_discordant, 0.5, alternative="two-sided").pvalue
    return {"b01_A_wrong_B_right": b01, "b10_A_right_B_wrong": b10,
            "n_discordant": n_discordant, "p_value": p_value}
