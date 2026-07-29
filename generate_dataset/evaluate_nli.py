"""
AGSC — NLI Cross-Encoder Evaluation
=====================================
Replaces the embedding + cosine pipeline with a purpose-built
Natural Language Inference (NLI) model that directly classifies whether
two queries have the same intent.

NLI label mapping:
  entailment    → cache HIT  (same intent → serve cached answer)
  neutral       → cache MISS (related but not same intent)
  contradiction → cache MISS (clearly different intent)

Available models (--model flag):
  minilm     cross-encoder/nli-MiniLM2-L6-H768      22MB   ~15ms  ← default
  deberta-s  cross-encoder/nli-deberta-v3-small      44MB   ~30ms
  deberta-b  cross-encoder/nli-deberta-v3-base      180MB   ~80ms
  roberta    cross-encoder/nli-roberta-base          125MB   ~50ms

Folder structure expected:
  generate_dataset/
    dataset_4/
      cat_A.csv
      cat_B.csv
      cat_C.csv
      cat_D.csv

The script auto-discovers and merges all cat_*.csv files.
Run from your project root (same level as generate_dataset/).

Usage:
  python evaluate_nli.py
  python evaluate_nli.py --dataset generate_dataset/dataset_4
  python evaluate_nli.py --model deberta-s
  python evaluate_nli.py --all-models
  python evaluate_nli.py --threshold neutral

Output:
  results_nli.csv          P/R/F1 overall + per category
  chart_nli_vs_agsc.png    comparison with your existing AGSC results
  chart_nli_per_cat.png    per-category breakdown
  scores_nli_<model>.csv   per-pair raw NLI scores (for error analysis)
"""

import argparse
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")

# ── Model registry ────────────────────────────────────────────────────────────
NLI_MODELS = {
    "minilm":    "cross-encoder/nli-MiniLM2-L6-H768",
    "deberta-s": "cross-encoder/nli-deberta-v3-small",
    "deberta-b": "cross-encoder/nli-deberta-v3-base",
    "roberta":   "cross-encoder/nli-roberta-base",
}
DEFAULT_MODEL = "minilm"

# ── Your existing AGSC results (hardcoded for comparison chart) ───────────────
# Update these if you re-ran experiments with different alpha
EXISTING_RESULTS = [
    {"method": "GPTCache\n(OpenAI)",     "P": 0.541, "R": 0.518, "F1": 0.518,
     "color": "#6B7280", "latency": "~0ms*"},
    {"method": "AGSC-YAKE\n(OpenAI)",    "P": 0.591, "R": 0.486, "F1": 0.486,
     "color": "#3B82F6", "latency": "~2ms"},
    {"method": "AGSC-KeyBERT\n(OpenAI)", "P": 0.635, "R": 0.732, "F1": 0.732,
     "color": "#10B981", "latency": "~105ms"},
]
NLI_COLOR = "#8B5CF6"


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loader — merges cat_*.csv files from folder structure
# ─────────────────────────────────────────────────────────────────────────────

# Column name aliases — add yours here if they differ
QUERY_A_ALIASES = ["query_a", "question_a", "q1", "query1", "sentence1", "text_a"]
QUERY_B_ALIASES = ["query_b", "question_b", "q2", "query2", "sentence2", "text_b"]
LABEL_ALIASES   = ["label", "intent_equivalent", "is_same", "same_intent", "match", "target", "y"]


def _find_col(df: pd.DataFrame, aliases: list[str], role: str) -> str:
    """Find the first matching column name from aliases list."""
    cols_lower = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in cols_lower:
            return cols_lower[alias.lower()]
    raise ValueError(
        f"Could not find '{role}' column in CSV.\n"
        f"  Columns found : {df.columns.tolist()}\n"
        f"  Expected one of: {aliases}"
    )


def load_dataset(dataset_dir: str) -> pd.DataFrame:
    """
    Discovers and merges all cat_*.csv files under dataset_dir.
    Normalises column names to: query_a, query_b, category, label.
    Infers 'category' from filename if not present as a column.
    """
    import glob, os

    pattern = os.path.join(dataset_dir, "cat_*.csv")
    files   = sorted(glob.glob(pattern))

    if not files:
        # Also try direct CSV if user passed a merged file path
        if dataset_dir.endswith(".csv") and os.path.isfile(dataset_dir):
            df = pd.read_csv(dataset_dir)
            print(f"  Loaded single file: {dataset_dir}  ({len(df)} rows)")
            return _normalise(df, source_file=None)
        raise FileNotFoundError(
            f"No cat_*.csv files found in: {dataset_dir}\n"
            f"  Make sure --dataset points to the folder containing cat_A.csv, cat_B.csv, etc.\n"
            f"  Current path tried: {os.path.abspath(dataset_dir)}"
        )

    frames = []
    for fpath in files:
        cat_name = os.path.splitext(os.path.basename(fpath))[0]  # e.g. "cat_A"
        cat_letter = cat_name.split("_")[-1].upper()             # e.g. "A"
        sub = pd.read_csv(fpath)
        sub = _normalise(sub, source_file=cat_letter)
        frames.append(sub)
        print(f"  {os.path.basename(fpath):<20} {len(sub):>4} rows  "
              f"| label dist: {sub['label'].value_counts().to_dict()}")

    df = pd.concat(frames, ignore_index=True)
    return df


def _normalise(df: pd.DataFrame, source_file: str | None) -> pd.DataFrame:
    """Rename columns to standard names; infer category from filename if missing."""
    df = df.copy()

    # query_a
    if "query_a" not in df.columns:
        old = _find_col(df, QUERY_A_ALIASES, "query_a")
        df.rename(columns={old: "query_a"}, inplace=True)

    # query_b
    if "query_b" not in df.columns:
        old = _find_col(df, QUERY_B_ALIASES, "query_b")
        df.rename(columns={old: "query_b"}, inplace=True)

    # label (covers intent_equivalent, is_same, etc.)
    if "label" not in df.columns:
        old = _find_col(df, LABEL_ALIASES, "label")
        df.rename(columns={old: "label"}, inplace=True)

    # category — infer from filename letter if column missing
    if "category" not in df.columns:
        if source_file:
            df["category"] = source_file
        else:
            df["category"] = "unknown"

    return df[["query_a", "query_b", "category", "label"]]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def safe_bool(v) -> bool:
    if isinstance(v, bool):   return v
    if isinstance(v, (int, float)): return bool(v)
    return str(v).strip().lower() in ("true", "1", "yes")


def metric_block(y_true, y_pred):
    """
    Returns (P, R, F1, acc, note).
    Single-class slices (e.g. Cat A = all positive, Cat B = all negative)
    make P/R/F1 undefined — we report accuracy + a note for those.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = round(float((y_true == y_pred).mean()), 4)
    unique = set(y_true.tolist())
    if len(unique) < 2:
        dominant = int(list(unique)[0])
        note = f"all-{'positive' if dominant == 1 else 'negative'}, acc={acc:.4f}"
        return 0.0, 0.0, 0.0, acc, note
    kw = dict(zero_division=0)
    P = round(float(precision_score(y_true, y_pred, **kw)), 4)
    R = round(float(recall_score(y_true, y_pred, **kw)), 4)
    F = round(float(f1_score(y_true, y_pred, **kw)), 4)
    return P, R, F, acc, ""


# ─────────────────────────────────────────────────────────────────────────────
# NLI model loading and inference
# ─────────────────────────────────────────────────────────────────────────────

def load_nli_model(model_id: str):
    from sentence_transformers.cross_encoder import CrossEncoder
    t0 = time.time()
    model = CrossEncoder(model_id)
    print(f"  Loaded in {time.time()-t0:.1f}s")
    return model


def get_label_map(model) -> dict:
    """
    Returns {label_name_lowercase: column_index} from model config.
    Falls back to standard NLI order if config unavailable.
    Standard order for most HuggingFace NLI models:
      contradiction=0, entailment=1, neutral=2
    But this varies — always read from config.
    """
    try:
        label2id = model.config.label2id
        return {k.lower(): int(v) for k, v in label2id.items()}
    except Exception:
        print("  ⚠  Could not read label2id from config. Using fallback order.")
        return {"contradiction": 0, "entailment": 1, "neutral": 2}


def run_inference(model, pairs: list, batch_size: int = 32) -> np.ndarray:
    """Returns (N, 3) raw logit scores. Higher = more likely."""
    return model.predict(pairs, batch_size=batch_size, show_progress_bar=True)


def logits_to_probs(scores: np.ndarray) -> np.ndarray:
    """Softmax over last axis."""
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def scores_to_decisions(scores: np.ndarray,
                         label_map: dict,
                         hit_labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      decisions   (N,) int array — 1=HIT, 0=MISS
      confidence  (N,) float array — max prob among hit labels
    """
    probs = logits_to_probs(scores)
    pred_idx = np.argmax(scores, axis=1)  # winning label per pair

    hit_indices = [label_map[l] for l in hit_labels if l in label_map]
    decisions   = np.isin(pred_idx, hit_indices).astype(int)
    confidence  = probs[:, hit_indices].max(axis=1)
    return decisions, confidence


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def full_eval(df: pd.DataFrame, preds: np.ndarray, method_name: str) -> dict:
    labels = df["label"].apply(safe_bool).astype(int).values
    cats   = df["category"].values
    P, R, F, acc, note = metric_block(labels, preds)
    per_cat = {}
    for cat in sorted(set(cats)):
        mask = cats == cat
        Pc, Rc, Fc, acc_c, note_c = metric_block(labels[mask], preds[mask])
        per_cat[cat] = {"P": Pc, "R": Rc, "F1": Fc, "acc": acc_c, "note": note_c}
    return {"method": method_name, "P": P, "R": R, "F1": F, "acc": acc,
            "note": note, "per_cat": per_cat}


def print_result(r: dict, ms_per_pair: float = None):
    lat = f"  | {ms_per_pair:.1f}ms/pair" if ms_per_pair else ""
    print(f"\n  ── {r['method'].replace(chr(10), ' ')}{lat}")
    print(f"     Overall  P={r['P']:.4f}  R={r['R']:.4f}  F1={r['F1']:.4f}  acc={r['acc']:.4f}")
    for cat, v in r["per_cat"].items():
        if v["note"]:
            # Single-class category — P/R/F1 undefined, show accuracy
            print(f"     Cat {cat}   [{v['note']}]")
        else:
            print(f"     Cat {cat}   P={v['P']:.4f}  R={v['R']:.4f}  F1={v['F1']:.4f}  acc={v['acc']:.4f}")


def print_label_distribution(scores: np.ndarray, label_map: dict, n_total: int):
    pred_idx = np.argmax(scores, axis=1)
    idx2label = {v: k for k, v in label_map.items()}
    print("  Label distribution on dataset:")
    for idx in sorted(idx2label):
        name  = idx2label[idx]
        count = (pred_idx == idx).sum()
        bar   = "█" * int(count / n_total * 40)
        print(f"    {name:<15} {count:4d}  ({count/n_total*100:5.1f}%)  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# Error analysis
# ─────────────────────────────────────────────────────────────────────────────

def save_per_pair_scores(df: pd.DataFrame, scores: np.ndarray, preds: np.ndarray,
                          confs: np.ndarray, label_map: dict, alias: str):
    """Save per-pair CSV for manual inspection of wrong predictions."""
    labels = df["label"].apply(safe_bool).astype(int).values
    probs  = logits_to_probs(scores)
    out    = df[["query_a", "query_b", "category", "label"]].copy()
    out["label_int"]   = labels
    out["nli_pred"]    = preds
    out["nli_conf"]    = confs.round(4)
    out["correct"]     = (preds == labels)

    idx2label = {v: k for k, v in label_map.items()}
    for idx in sorted(idx2label):
        out[f"prob_{idx2label[idx]}"] = probs[:, idx].round(4)

    fname = f"scores_nli_{alias}.csv"
    out.to_csv(fname, index=False)
    # Show a few errors
    errors = out[~out["correct"]]
    print(f"\n  Per-pair scores saved: {fname}")
    print(f"  Errors: {len(errors)}/{len(out)} pairs misclassified")
    if len(errors) > 0:
        print(f"\n  Sample errors (first 3):")
        for _, row in errors.head(3).iterrows():
            print(f"    [{row['category']}] label={int(row['label_int'])}  pred={int(row['nli_pred'])}")
            print(f"      A: {row['query_a'][:70]}")
            print(f"      B: {row['query_b'][:70]}")


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(nli_results: list[dict], latencies: dict,
                     output: str = "chart_nli_vs_agsc.png"):
    all_bars = list(EXISTING_RESULTS)
    for r in nli_results:
        lat_str = f"{latencies.get(r['model'], 0):.0f}ms"
        all_bars.append({
            "method": r["method"],
            "P":  r["P"],
            "R":  r["R"],
            "F1": r["F1"],
            "color": NLI_COLOR,
            "latency": lat_str,
        })

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    metrics = ["P", "R", "F1"]
    titles  = ["Precision", "Recall", "F1 Score"]

    for ax, metric, title in zip(axes, metrics, titles):
        vals   = [b[metric] for b in all_bars]
        colors = [b["color"] for b in all_bars]
        xlabels = [b["method"] for b in all_bars]
        x = np.arange(len(all_bars))

        bars = ax.bar(x, vals, color=colors, alpha=0.85, width=0.65)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=11)
        ax.axhline(0.5, color="gray", linewidth=0.5, linestyle="--", alpha=0.4)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    legend_items = [
        mpatches.Patch(color="#6B7280", label="GPTCache (baseline)"),
        mpatches.Patch(color="#3B82F6", label="AGSC-YAKE"),
        mpatches.Patch(color="#10B981", label="AGSC-KeyBERT"),
        mpatches.Patch(color=NLI_COLOR,  label="NLI cross-encoder"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Cache decision methods: P / R / F1\n"
                 "(dashed = 0.5 reference)", fontsize=12)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output}")
    plt.close()


def plot_per_cat(nli_results: list[dict], output: str = "chart_nli_per_cat.png"):
    if not nli_results:
        return
    cats   = sorted(nli_results[0]["per_cat"].keys())
    n      = len(nli_results)
    x      = np.arange(len(cats))
    width  = 0.75 / max(n, 1)
    shades = ["#8B5CF6", "#A78BFA", "#6D28D9", "#C4B5FD"]

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, r in enumerate(nli_results):
        f1s    = [r["per_cat"][c]["F1"] for c in cats]
        offset = (i - n/2 + 0.5) * width
        bars   = ax.bar(x + offset, f1s, width * 0.9,
                        label=r["method"].replace("\n", " "),
                        color=shades[i % len(shades)], alpha=0.85)
        for bar, val in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cat {c}" for c in cats], fontsize=10)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("NLI cross-encoder — per-category F1")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    default="generate_dataset/dataset_4",
                        help="Path to folder containing cat_A.csv, cat_B.csv, etc. "
                             "(default: generate_dataset/dataset_4)")
    parser.add_argument("--model",      default=DEFAULT_MODEL,
                        choices=list(NLI_MODELS.keys()))
    parser.add_argument("--all-models", action="store_true",
                        help="Run all NLI model variants sequentially")
    parser.add_argument("--threshold",  default="strict",
                        choices=["strict", "neutral"],
                        help=("strict  → only entailment = HIT  (higher precision)\n"
                              "neutral → entailment + neutral = HIT (higher recall)"))
    parser.add_argument("--batch",      type=int, default=32)
    parser.add_argument("--output",     default="results_nli.csv")
    args = parser.parse_args()

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"AGSC NLI Evaluation")
    print(f"{'='*60}")
    print(f"\nDataset folder : {args.dataset}")
    df = load_dataset(args.dataset)
    print(f"\nTotal pairs : {len(df)}")
    print(f"Categories  : {df['category'].value_counts().to_dict()}")

    pairs = list(zip(df["query_a"].tolist(), df["query_b"].tolist()))
    models_to_run = list(NLI_MODELS.keys()) if args.all_models else [args.model]

    # ── Hit label strategy ─────────────────────────────────────────────────
    hit_labels = (["entailment"]
                  if args.threshold == "strict"
                  else ["entailment", "neutral"])
    print(f"\nHit strategy : '{args.threshold}' → HIT if NLI predicts {hit_labels}")

    # ── Run models ─────────────────────────────────────────────────────────
    all_results = []
    latencies   = {}

    for alias in models_to_run:
        model_id = NLI_MODELS[alias]
        print(f"\n{'─'*60}")
        print(f"Model: {alias}  ({model_id})")
        print(f"{'─'*60}")

        model     = load_nli_model(model_id)
        label_map = get_label_map(model)
        print(f"  Label map : {label_map}")

        # Warmup pass
        model.predict([("warmup", "warmup")], batch_size=1)

        # Timed inference
        t0     = time.time()
        scores = run_inference(model, pairs, batch_size=args.batch)
        elapsed = time.time() - t0
        ms_pp   = elapsed / len(df) * 1000
        latencies[alias] = ms_pp
        print(f"  Inference : {elapsed:.1f}s total | {ms_pp:.1f}ms per pair")

        print_label_distribution(scores, label_map, len(df))

        preds, confs = scores_to_decisions(scores, label_map, hit_labels)

        method_name = f"NLI-{alias}\n({args.threshold})"
        r = full_eval(df, preds, method_name)
        r["model"]      = alias
        r["model_id"]   = model_id
        r["ms_per_pair"]= round(ms_pp, 2)
        r["threshold"]  = args.threshold
        all_results.append(r)

        print_result(r, ms_pp)
        save_per_pair_scores(df, scores, preds, confs, label_map, alias)

        del model  # free memory before next model

    # ── Summary table ──────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("FULL COMPARISON  (your existing results + NLI)")
    print(f"{'='*65}")
    print(f"  {'Method':<32} {'P':>7} {'R':>7} {'F1':>7} {'Latency':>10}")
    print(f"  {'─'*61}")
    for e in EXISTING_RESULTS:
        name = e["method"].replace("\n", " ")
        print(f"  {name:<32} {e['P']:>7.4f} {e['R']:>7.4f} {e['F1']:>7.4f} {e['latency']:>10}")
    print(f"  {'─'*61}")
    for r in all_results:
        name = r["method"].replace("\n", " ")
        lat  = f"{r['ms_per_pair']:.1f}ms"
        print(f"  {name:<32} {r['P']:>7.4f} {r['R']:>7.4f} {r['F1']:>7.4f} {lat:>10}")
    print(f"\n  * GPTCache uses precomputed cosine — no live inference cost")
    print(f"    LLM call reference latency: ~2000ms")

    # ── Save CSV ───────────────────────────────────────────────────────────
    rows = []
    for r in all_results:
        row = {k: r[k] for k in ("model", "model_id", "threshold",
                                   "ms_per_pair", "P", "R", "F1", "acc")}
        for cat, v in r["per_cat"].items():
            row[f"P_{cat}"]   = v["P"]
            row[f"R_{cat}"]   = v["R"]
            row[f"F1_{cat}"]  = v["F1"]
            row[f"acc_{cat}"] = v["acc"]
            row[f"note_{cat}"]= v["note"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"\nResults saved : {args.output}")

    # ── Charts ─────────────────────────────────────────────────────────────
    print("\nGenerating charts...")
    plot_comparison(all_results, latencies, "chart_nli_vs_agsc.png")
    plot_per_cat(all_results, "chart_nli_per_cat.png")

    print("\nDone.\n")


if __name__ == "__main__":
    main()