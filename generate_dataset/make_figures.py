"""
Phase 6 — regenerates every figure from results_master.csv / pareto_points.csv
under the unified protocol. Replaces the old per-script, per-run charts.
Saves to figures/ at 300 dpi.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import common_eval as ce
from pareto_analysis import pareto_front

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
DPI = 300

METHOD_COLOR = {
    "gptcache": "#73726c", "agsc_yake": "#2a78d6", "agsc_keybert": "#1baf7a",
    "nli": "#4a3aa7", "llm": "#eda100",
}
METHOD_LABEL = {
    "gptcache": "GPTCache (cosine baseline)", "agsc_yake": "AGSC-YAKE",
    "agsc_keybert": "AGSC-KeyBERT", "nli": "NLI (reference)", "llm": "Local LLM (reference)",
}


def savefig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


# ─────────────────────────────────────────────────────────────────────────
# 1. Pareto plot
# ─────────────────────────────────────────────────────────────────────────

def fig_pareto():
    pts = pd.read_csv("pareto_points.csv")
    fig, ax = plt.subplots(figsize=(8, 6))

    for method in ["gptcache", "agsc_yake", "agsc_keybert"]:
        sub = pts[pts.method == method]
        ax.scatter(sub.cat_d_fp_rate, sub.cat_a_recall, s=14, alpha=0.35,
                   color=METHOD_COLOR[method], label=METHOD_LABEL[method], zorder=2)

    for method in ["nli", "llm"]:
        sub = pts[pts.method == method]
        ax.scatter(sub.cat_d_fp_rate, sub.cat_a_recall, s=220, marker="*",
                   color=METHOD_COLOR[method], edgecolor="black", linewidth=0.8,
                   label=METHOD_LABEL[method], zorder=5)

    frontier = pts[pts.is_pareto_optimal].sort_values("cat_d_fp_rate")
    ax.plot(frontier.cat_d_fp_rate, frontier.cat_a_recall, color="black",
            linewidth=1.4, linestyle="--", zorder=4, label="Pareto frontier")
    ax.scatter(frontier.cat_d_fp_rate, frontier.cat_a_recall, s=90, facecolor="none",
               edgecolor="black", linewidth=1.6, zorder=6)

    ax.set_xlabel("Category-D false-positive rate (lower = more adversarially robust)")
    ax.set_ylabel("Category-A recall (higher = better paraphrase recovery)")
    ax.set_title("Pareto frontier: adversarial robustness vs. paraphrase recall\n"
                 "(all 356 swept configs, unified protocol)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower right")
    savefig("pareto_frontier.png")


# ─────────────────────────────────────────────────────────────────────────
# 2. Baseline tau curve vs AGSC alpha/tau_h curves, P-R plane
# ─────────────────────────────────────────────────────────────────────────

def fig_pr_curves():
    master = pd.read_csv("results_master.csv")
    full = master[(master.split == "full") & (master.category == "ALL")]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for method in ["gptcache", "agsc_yake", "agsc_keybert"]:
        sub = full[full.method == method].dropna(subset=["precision", "recall"])
        is_p = pareto_front(sub.rename(columns={"recall": "x", "precision": "y"}), "x", "y",
                            x_minimize=False, y_minimize=False)
        # For a P-R curve we want the upper-right (max P at each R) envelope:
        # maximize both recall and precision -> standard Pareto with both "higher better"
        env = sub[is_p].sort_values("recall")
        ax.plot(env.recall, env.precision, marker="o", markersize=3.5, linewidth=1.6,
               color=METHOD_COLOR[method], label=f"{METHOD_LABEL[method]} (grid envelope)")
        ax.scatter(sub.recall, sub.precision, s=6, alpha=0.15, color=METHOD_COLOR[method])

    for method in ["nli", "llm"]:
        sub = full[full.method == method]
        ax.scatter(sub.recall, sub.precision, s=220, marker="*", color=METHOD_COLOR[method],
                  edgecolor="black", linewidth=0.8, label=METHOD_LABEL[method], zorder=5)

    ax.set_xlabel("Recall (overall, hit class)")
    ax.set_ylabel("Precision (overall, hit class)")
    ax.set_title("Precision-Recall: GPTCache tau-sweep vs. AGSC alpha/tau_h grid envelope\n"
                 "(full 800 pairs, unified protocol)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower left")
    savefig("pr_curves.png")


# ─────────────────────────────────────────────────────────────────────────
# 3. Corrected per-category chart — accuracy, never F1=0.00 for single-class
# ─────────────────────────────────────────────────────────────────────────

def fig_per_category_corrected():
    master = pd.read_csv("results_master.csv")
    full = master[(master.split == "full") & (master.category != "ALL")]

    methods = ["gptcache", "agsc_yake", "agsc_keybert", "nli", "llm"]
    default_config = {
        "gptcache": "tau0.7", "agsc_yake": "a0.5_th0.5_ta0", "agsc_keybert": "a0.5_th0.5_ta0",
        "nli": "deberta-s_strict", "llm": "gemma2_2b_zeroshot",
    }
    cats = ["A", "B", "C", "D"]
    x = np.arange(len(cats))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, method in enumerate(methods):
        sub = full[(full.method == method) & (full.config_id == default_config[method])]
        sub = sub.set_index("category").reindex(cats)
        acc = sub["accuracy"].to_numpy(float)
        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, acc, width * 0.92, color=METHOD_COLOR[method],
                     label=METHOD_LABEL[method], alpha=0.9)
        for bar, val in zip(bars, acc):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}",
                   ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cat {c}" for c in cats], fontsize=11)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Per-category accuracy, all methods (default configs, unified protocol)\n"
                 "A/B/C/D are single-class -> accuracy shown, never an undefined F1=0.00")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    savefig("chart_nli_per_cat.png")  # keeps old filename so downstream refs still resolve


# ─────────────────────────────────────────────────────────────────────────
# 4. Cost vs F1
# ─────────────────────────────────────────────────────────────────────────

def fig_cost_vs_f1():
    master = pd.read_csv("results_master.csv")
    full = master[(master.split == "full") & (master.category == "ALL")]

    # Embedding API cost carried over unchanged from the original assumption
    # (OpenAI text-embedding-3-small, ~$0.002 / 1M lookups at typical query
    # length) -- NOT recomputed under this protocol; local/reference methods
    # are genuinely zero marginal cost.
    # (method, config_id, cost, label xy-offset in points)
    points = [
        ("gptcache", "tau0.7", 0.002, (10, 10)),
        ("agsc_yake", "a0.5_th0.5_ta0", 0.002, (10, -26)),
        ("agsc_keybert", "a0.5_th0.5_ta0", 0.002, (10, 8)),
        ("nli", "deberta-s_strict", 0.0, (10, 12)),
        ("llm", "gemma2_2b_zeroshot", 0.0, (10, -30)),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for method, config_id, cost, xytext in points:
        row = full[(full.method == method) & (full.config_id == config_id)].iloc[0]
        ax.scatter(cost, row.f1, s=110, color=METHOD_COLOR[method], zorder=4,
                  edgecolor="black", linewidth=0.6)
        ax.annotate(f"{METHOD_LABEL[method]}\nF1={row.f1:.3f}", (cost, row.f1), fontsize=8,
                   textcoords="offset points", xytext=xytext)

    ax.axvline(0.0, color="gray", linewidth=0.6, linestyle="--", alpha=0.5, label="Zero marginal cost")
    ax.set_xlabel("Estimated cost per 1M lookups (USD)")
    ax.set_ylabel("F1 score (full 800 pairs, default config)")
    ax.set_xlim(-0.00035, 0.0027)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("F1 vs. marginal cost per lookup — unified protocol numbers")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9)
    savefig("chart_cost_vs_f1.png")


def main():
    fig_pareto()
    fig_pr_curves()
    fig_per_category_corrected()
    fig_cost_vs_f1()


if __name__ == "__main__":
    main()
