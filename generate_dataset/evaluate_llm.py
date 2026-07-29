"""
AGSC — Lightweight LLM Evaluation (via Ollama)
================================================
Uses small generative LLMs as zero-shot cache hit/miss classifiers.
Primary motivation: TOKEN COST REDUCTION at production scale.

The model reads two queries and answers YES/NO — no embeddings, no cosine,
no threshold tuning. Runs fully locally via Ollama (zero marginal cost).

Models supported (install via `ollama pull <name>`):
  llama3.2:1b     ~1.3GB   fastest,  weakest
  llama3.2:3b     ~2.0GB   good balance
  gemma2:2b       ~1.6GB   strong for its size
  phi3.5:mini     ~2.2GB   strong reasoning
  qwen2.5:3b      ~2.0GB   strong, multilingual

Setup:
  1. Install Ollama: https://ollama.com/download
  2. Pull a model:   ollama pull llama3.2:1b
  3. Run:            python evaluate_llm.py --dataset datasets/dataset_4

Usage:
  python evaluate_llm.py --dataset datasets/dataset_4
  python evaluate_llm.py --dataset datasets/dataset_4 --model gemma2:2b
  python evaluate_llm.py --dataset datasets/dataset_4 --all-models
  python evaluate_llm.py --dataset datasets/dataset_4 --model llama3.2:1b --sample 100

Output:
  results_llm.csv             P/R/F1 + token cost per model
  chart_llm_vs_all.png        comparison with AGSC + NLI results
  scores_llm_<model>.csv      per-pair predictions + raw response
"""

import argparse
import glob
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import requests
from sklearn.metrics import precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")

# ── Ollama config ─────────────────────────────────────────────────────────────
OLLAMA_URL    = "http://localhost:11434/api/generate"
OLLAMA_CHAT   = "http://localhost:11434/api/chat"
CONNECT_TIMEOUT = 5    # seconds — fail fast if Ollama not running
REQUEST_TIMEOUT = 60   # per-request timeout

# ── Models to evaluate ────────────────────────────────────────────────────────
LLM_MODELS = {
    "llama3.2:1b":   {"size_gb": 1.3, "params": "1B"},
    "llama3.2:3b":   {"size_gb": 2.0, "params": "3B"},
    "gemma2:2b":     {"size_gb": 1.6, "params": "2B"},
    "phi3.5:mini":   {"size_gb": 2.2, "params": "3.8B"},
    "qwen2.5:3b":    {"size_gb": 2.0, "params": "3B"},
}
DEFAULT_MODEL = "llama3.2:1b"

# ── Token cost table ($/1M tokens, as of mid-2025) ───────────────────────────
# For API comparison — local Ollama has zero cost
API_COSTS = {
    "gpt-4o-mini":       {"input": 0.15,  "output": 0.60},
    "gemini-1.5-flash":  {"input": 0.075, "output": 0.30},
    "llama3.1-8b-groq":  {"input": 0.05,  "output": 0.08},
    "ollama-local":      {"input": 0.0,   "output": 0.0},
}

# ── Your existing results for comparison chart ────────────────────────────────
EXISTING_RESULTS = [
    {"method": "GPTCache\n(OpenAI)",      "P": 0.541, "R": 0.518, "F1": 0.518, "color": "#73726c", "latency": "~0ms"},
    {"method": "AGSC-YAKE\n(OpenAI)",     "P": 0.591, "R": 0.486, "F1": 0.486, "color": "#2a78d6", "latency": "~2ms"},
    {"method": "AGSC-KeyBERT\n(OpenAI)",  "P": 0.635, "R": 0.732, "F1": 0.732, "color": "#1baf7a", "latency": "~105ms"},
    {"method": "NLI-DeBERTa-s\n(strict)", "P": 0.823, "R": 0.905, "F1": 0.862, "color": "#4a3aa7", "latency": "~64ms"},
]
LLM_COLOR = "#eda100"


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loader (same as evaluate_nli.py)
# ─────────────────────────────────────────────────────────────────────────────

QUERY_A_ALIASES = ["query_a", "question_a", "q1", "query1", "sentence1", "text_a"]
QUERY_B_ALIASES = ["query_b", "question_b", "q2", "query2", "sentence2", "text_b"]
LABEL_ALIASES   = ["label", "intent_equivalent", "is_same", "same_intent", "match", "target", "y"]


def _find_col(df, aliases, role):
    cols_lower = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in cols_lower:
            return cols_lower[alias.lower()]
    raise ValueError(f"Could not find '{role}' column. Found: {df.columns.tolist()}")


def _normalise(df, source_file=None):
    df = df.copy()
    if "query_a" not in df.columns:
        df.rename(columns={_find_col(df, QUERY_A_ALIASES, "query_a"): "query_a"}, inplace=True)
    if "query_b" not in df.columns:
        df.rename(columns={_find_col(df, QUERY_B_ALIASES, "query_b"): "query_b"}, inplace=True)
    if "label" not in df.columns:
        df.rename(columns={_find_col(df, LABEL_ALIASES, "label"): "label"}, inplace=True)
    if "category" not in df.columns:
        df["category"] = source_file if source_file else "unknown"
    return df[["query_a", "query_b", "category", "label"]]


def load_dataset(dataset_dir):
    if dataset_dir.endswith(".csv") and os.path.isfile(dataset_dir):
        df = pd.read_csv(dataset_dir)
        return _normalise(df)

    files = sorted(glob.glob(os.path.join(dataset_dir, "cat_*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No cat_*.csv files found in: {dataset_dir}\n"
            f"  Tried: {os.path.abspath(dataset_dir)}"
        )
    frames = []
    for fpath in files:
        cat_letter = os.path.splitext(os.path.basename(fpath))[0].split("_")[-1].upper()
        sub = pd.read_csv(fpath)
        sub = _normalise(sub, source_file=cat_letter)
        frames.append(sub)
        print(f"  {os.path.basename(fpath):<20} {len(sub):>4} rows")
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def safe_bool(v):
    if isinstance(v, bool):        return v
    if isinstance(v, (int, float)): return bool(v)
    return str(v).strip().lower() in ("true", "1", "yes")


def metric_block(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = round(float((y_true == y_pred).mean()), 4)
    if len(set(y_true.tolist())) < 2:
        dominant = int(list(set(y_true.tolist()))[0])
        note = f"all-{'positive' if dominant == 1 else 'negative'}, acc={acc:.4f}"
        return 0.0, 0.0, 0.0, acc, note
    kw = dict(zero_division=0)
    P = round(float(precision_score(y_true, y_pred, **kw)), 4)
    R = round(float(recall_score(y_true, y_pred, **kw)), 4)
    F = round(float(f1_score(y_true, y_pred, **kw)), 4)
    return P, R, F, acc, ""


# ─────────────────────────────────────────────────────────────────────────────
# Prompt design
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = ""  # rolled into user prompt for small models

# Prompt variants — selected per model size
# Small models (1B) need zero-shot, ultra-literal prompts.
# Larger models (2B+) can handle richer framing.

PROMPT_SIMPLE = (
    "Question 1: \"{a}\"\n"
    "Question 2: \"{b}\"\n"
    "Do Question 1 and Question 2 ask for the same information?\n"
    "Answer YES or NO:"
)

PROMPT_RICH = (
    "You are deciding whether two user questions are equivalent — "
    "meaning the same answer would satisfy both.\n\n"
    "Question 1: \"{a}\"\n"
    "Question 2: \"{b}\"\n\n"
    "Are these questions equivalent? Reply with one word only — YES or NO:\n"
)

# Models that need the simple prompt (too small for rich framing)
SIMPLE_PROMPT_MODELS = {"llama3.2:1b", "llama3.2:1b-instruct"}

def build_prompt(query_a: str, query_b: str, model: str = "") -> str:
    template = PROMPT_SIMPLE if model in SIMPLE_PROMPT_MODELS else PROMPT_RICH
    return template.format(a=query_a, b=query_b)


# ─────────────────────────────────────────────────────────────────────────────
# Response parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_yes_no(raw: str) -> tuple[int, bool]:
    """
    Returns (decision, is_clean).
    decision: 1=YES (cache hit), 0=NO (cache miss)
    is_clean: True if model followed instructions exactly
    """
    cleaned = raw.strip().lower()
    # Exact match
    if cleaned == "yes":  return 1, True
    if cleaned == "no":   return 0, True
    # First word match (model added explanation)
    first = re.split(r"[\s,.\n]", cleaned)[0]
    if first == "yes": return 1, False
    if first == "no":  return 0, False
    # Contains match
    if "yes" in cleaned[:20]: return 1, False
    if "no"  in cleaned[:20]: return 0, False
    # Default: treat as miss (conservative)
    return 0, False


# ─────────────────────────────────────────────────────────────────────────────
# Ollama API
# ─────────────────────────────────────────────────────────────────────────────

def check_ollama():
    """Check if Ollama is running and return available models."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=CONNECT_TIMEOUT)
        r.raise_for_status()
        available = [m["name"] for m in r.json().get("models", [])]
        return True, available
    except requests.exceptions.ConnectionError:
        return False, []
    except Exception as e:
        return False, []


def call_ollama(model: str, query_a: str, query_b: str) -> dict:
    """
    Single inference call via Ollama chat API.
    Returns dict with keys: response, decision, is_clean,
                             prompt_tokens, output_tokens, latency_ms
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},  # empty string for small models — avoids conflicting instructions
            {"role": "user",   "content": build_prompt(query_a, query_b, model=model)},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,     # tiny randomness avoids always-NO collapse
            "num_predict": 3,       # YES or NO is 1 token; 3 is a safe ceiling
            "top_p": 0.9,
            "stop": ["\n", "Q1", "Q2", "Example"],  # stop at newline after YES/NO
        }
    }
    t0 = time.time()
    r  = requests.post(OLLAMA_CHAT, json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    latency_ms = (time.time() - t0) * 1000

    data = r.json()
    raw  = data.get("message", {}).get("content", "").strip()
    decision, is_clean = parse_yes_no(raw)

    prompt_tokens = data.get("prompt_eval_count", 0)
    output_tokens = data.get("eval_count", 0)

    return {
        "response":      raw,
        "decision":      decision,
        "is_clean":      is_clean,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "latency_ms":    round(latency_ms, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cost calculation
# ─────────────────────────────────────────────────────────────────────────────

def compute_cost_report(total_prompt_tokens: int, total_output_tokens: int,
                         n_pairs: int) -> dict:
    """
    Computes cost per 1,000 cache lookups for local (free) and
    API alternatives at equivalent token counts.
    """
    avg_prompt = total_prompt_tokens / n_pairs
    avg_output = total_output_tokens / n_pairs

    report = {}
    for provider, rates in API_COSTS.items():
        cost_per_lookup = (avg_prompt * rates["input"] + avg_output * rates["output"]) / 1_000_000
        cost_per_1k     = cost_per_lookup * 1000
        report[provider] = {
            "avg_prompt_tokens": round(avg_prompt, 1),
            "avg_output_tokens": round(avg_output, 1),
            "cost_per_lookup_usd": round(cost_per_lookup, 6),
            "cost_per_1k_usd":    round(cost_per_1k, 4),
            "cost_per_1M_usd":    round(cost_per_lookup * 1_000_000, 2),
        }
    return report


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_model(df: pd.DataFrame, model: str, sample_n: int = None) -> dict:
    """Run a single Ollama model on the dataset."""
    eval_df = df.sample(n=sample_n, random_state=42) if sample_n else df
    n = len(eval_df)
    print(f"\n  Evaluating {n} pairs with {model} ...")

    predictions   = []
    raw_responses = []
    latencies     = []
    prompt_tokens_list = []
    output_tokens_list = []
    unclean_count = 0

    for i, (_, row) in enumerate(eval_df.iterrows()):
        result = call_ollama(model, row["query_a"], row["query_b"])
        predictions.append(result["decision"])
        raw_responses.append(result["response"])
        latencies.append(result["latency_ms"])
        prompt_tokens_list.append(result["prompt_tokens"])
        output_tokens_list.append(result["output_tokens"])
        if not result["is_clean"]:
            unclean_count += 1

        if (i + 1) % 50 == 0 or (i + 1) == n:
            avg_lat = np.mean(latencies[-50:])
            print(f"    [{i+1}/{n}]  avg latency: {avg_lat:.0f}ms  "
                  f"unclean responses so far: {unclean_count}")

    labels = eval_df["label"].apply(safe_bool).astype(int).values
    cats   = eval_df["category"].values
    preds  = np.array(predictions)

    P, R, F, acc, _ = metric_block(labels, preds)
    per_cat = {}
    for cat in sorted(set(cats)):
        mask = cats == cat
        Pc, Rc, Fc, acc_c, note_c = metric_block(labels[mask], preds[mask])
        per_cat[cat] = {"P": Pc, "R": Rc, "F1": Fc, "acc": acc_c, "note": note_c}

    total_prompt = sum(prompt_tokens_list)
    total_output = sum(output_tokens_list)
    cost_report  = compute_cost_report(total_prompt, total_output, n)

    # Save per-pair scores
    out_df = eval_df.copy()
    out_df["label_int"]    = labels
    out_df["llm_pred"]     = preds
    out_df["correct"]      = (preds == labels)
    out_df["raw_response"] = raw_responses
    out_df["latency_ms"]   = latencies
    out_df["prompt_tokens"]= prompt_tokens_list
    out_df["output_tokens"]= output_tokens_list

    safe_name = model.replace(":", "_").replace("/", "_")
    score_file = f"scores_llm_{safe_name}.csv"
    out_df.to_csv(score_file, index=False)

    errors = out_df[~out_df["correct"]]
    print(f"\n  Results for {model}:")
    print(f"    Overall  P={P:.4f}  R={R:.4f}  F1={F:.4f}  acc={acc:.4f}")
    for cat, v in per_cat.items():
        if v["note"]:
            print(f"    Cat {cat}   [{v['note']}]")
        else:
            print(f"    Cat {cat}   P={v['P']:.4f}  R={v['R']:.4f}  F1={v['F1']:.4f}")

    avg_lat = float(np.mean(latencies))
    print(f"    Latency  avg={avg_lat:.0f}ms/pair  total={sum(latencies)/1000:.1f}s")
    print(f"    Tokens   prompt_avg={cost_report['ollama-local']['avg_prompt_tokens']:.0f}  "
          f"output_avg={cost_report['ollama-local']['avg_output_tokens']:.0f}")
    print(f"    Unclean responses: {unclean_count}/{n} "
          f"({unclean_count/n*100:.1f}%) — parsed from first word")
    print(f"    Per-pair scores saved: {score_file}")

    if len(errors) > 0:
        print(f"\n    Sample errors (first 3):")
        for _, erow in errors.head(3).iterrows():
            print(f"      [{erow['category']}] label={int(erow['label_int'])}  "
                  f"pred={int(erow['llm_pred'])}  raw='{erow['raw_response'][:30]}'")
            print(f"        A: {erow['query_a'][:65]}")
            print(f"        B: {erow['query_b'][:65]}")

    return {
        "model":         model,
        "n_pairs":       n,
        "P": P, "R": R, "F1": F, "acc": acc,
        "per_cat":       per_cat,
        "avg_latency_ms": round(avg_lat, 1),
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_output,
        "unclean_pct":   round(unclean_count / n * 100, 1),
        "cost_report":   cost_report,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cost table printer
# ─────────────────────────────────────────────────────────────────────────────

def print_cost_table(results: list[dict]):
    print(f"\n{'='*70}")
    print("TOKEN COST ANALYSIS")
    print("(What it would cost if running on API instead of local Ollama)")
    print(f"{'='*70}")
    print(f"  {'Model':<20} {'Avg prompt tok':>15} {'Avg out tok':>12} "
          f"{'Cost/1K lookups':>16} {'Cost/1M lookups':>16}")
    print(f"  {'─'*65}")

    for r in results:
        cr = r["cost_report"]
        for provider in ["ollama-local", "gpt-4o-mini", "gemini-1.5-flash"]:
            info = cr[provider]
            cost_1k = f"${info['cost_per_1k_usd']:.4f}" if info['cost_per_1k_usd'] > 0 else "FREE"
            cost_1m = f"${info['cost_per_1M_usd']:.2f}" if info['cost_per_1M_usd'] > 0 else "FREE"
            name = f"{r['model']} / {provider}"
            print(f"  {name:<38} {info['avg_prompt_tokens']:>8.0f}         "
                  f"{info['avg_output_tokens']:>5.0f}     {cost_1k:>12}     {cost_1m:>12}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(llm_results: list[dict], output: str = "chart_llm_vs_all.png"):
    all_bars = list(EXISTING_RESULTS)
    for r in llm_results:
        all_bars.append({
            "method": r["model"].replace(":", "\n"),
            "P": r["P"], "R": r["R"], "F1": r["F1"],
            "color": LLM_COLOR,
            "latency": f"{r['avg_latency_ms']:.0f}ms",
        })

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    metrics = ["P", "R", "F1"]
    titles  = ["Precision", "Recall", "F1 Score"]

    for ax, metric, title in zip(axes, metrics, titles):
        vals   = [b[metric] for b in all_bars]
        colors = [b["color"] for b in all_bars]
        xlabels= [b["method"] for b in all_bars]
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
        mpatches.Patch(color="#73726c", label="GPTCache"),
        mpatches.Patch(color="#2a78d6", label="AGSC-YAKE"),
        mpatches.Patch(color="#1baf7a", label="AGSC-KeyBERT"),
        mpatches.Patch(color="#4a3aa7", label="NLI-DeBERTa-s"),
        mpatches.Patch(color=LLM_COLOR, label="Local LLM (Ollama)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("All methods: P / R / F1 — including lightweight LLMs", fontsize=12)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"\n  Chart saved: {output}")
    plt.close()


def plot_cost_vs_f1(llm_results: list[dict], output: str = "chart_cost_vs_f1.png"):
    """F1 vs estimated cost per 1M lookups (using gpt-4o-mini rates as reference)."""
    # Reference points
    ref = [
        ("OpenAI embed\n(GPTCache)",   0.002, 0.518),
        ("OpenAI embed\n(AGSC-KB)",    0.002, 0.732),
        ("NLI-DeBERTa-s\n(local)",     0.0,   0.862),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ref_colors = ["#73726c", "#1baf7a", "#4a3aa7"]
    for (name, cost, f1), col in zip(ref, ref_colors):
        ax.scatter(cost, f1, s=80, color=col, zorder=4)
        ax.annotate(name, (cost, f1), fontsize=8, alpha=0.8,
                    textcoords="offset points", xytext=(6, 3))

    for r in llm_results:
        cost = r["cost_report"]["gpt-4o-mini"]["cost_per_1M_usd"]
        ax.scatter(0.0, r["F1"], s=80, color=LLM_COLOR, zorder=4)
        ax.annotate(r["model"], (0.0, r["F1"]), fontsize=8,
                    textcoords="offset points", xytext=(6, -8), color="#633806")

    ax.set_xlabel("Estimated cost per 1M lookups (USD, gpt-4o-mini rates)")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("F1 vs token cost — all methods")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0.0, color="gray", linewidth=0.5, linestyle="--", alpha=0.4,
               label="Zero cost (local)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"  Chart saved: {output}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    default="generate_dataset/dataset_4")
    parser.add_argument("--model",      default=DEFAULT_MODEL,
                        help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--all-models", action="store_true",
                        help="Run all models in LLM_MODELS registry")
    parser.add_argument("--sample",     type=int, default=None,
                        help="Evaluate on a random sample of N pairs (for quick testing)")
    parser.add_argument("--output",     default="results_llm.csv")
    args = parser.parse_args()

    # ── Check Ollama ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("AGSC LLM Evaluation (Ollama)")
    print(f"{'='*60}")

    running, available = check_ollama()
    if not running:
        print("\n  ❌  Ollama is not running.")
        print("      Start it with: ollama serve")
        print("      Install from:  https://ollama.com/download")
        return

    print(f"\n  Ollama running. Available models: {available}")

    # ── Load dataset ─────────────────────────────────────────────────────────
    print(f"\nDataset: {args.dataset}")
    df = load_dataset(args.dataset)
    print(f"Total  : {len(df)} pairs | cats: {df['category'].value_counts().to_dict()}")
    if args.sample:
        print(f"Sample : {args.sample} pairs (--sample flag set)")

    # ── Models to run ────────────────────────────────────────────────────────
    models_to_run = list(LLM_MODELS.keys()) if args.all_models else [args.model]
    # Check which are pulled
    for m in models_to_run:
        base = m.split(":")[0]
        pulled = any(base in a for a in available)
        if not pulled:
            print(f"\n  ⚠  Model '{m}' not found in Ollama.")
            print(f"     Pull it with: ollama pull {m}")

    # ── Run evaluation ───────────────────────────────────────────────────────
    all_results = []
    for model in models_to_run:
        print(f"\n{'─'*60}")
        print(f"Model: {model}")
        print(f"{'─'*60}")
        try:
            r = run_model(df, model, sample_n=args.sample)
            all_results.append(r)
        except requests.exceptions.HTTPError as e:
            print(f"  ❌  HTTP error: {e}. Is '{model}' pulled? Run: ollama pull {model}")
        except Exception as e:
            print(f"  ❌  Error: {e}")

    if not all_results:
        print("\nNo results collected. Exiting.")
        return

    # ── Final summary table ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("FULL COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Method':<32} {'P':>7} {'R':>7} {'F1':>7} {'Latency':>10} {'Unclean%':>9}")
    print(f"  {'─'*68}")
    for e in EXISTING_RESULTS:
        name = e["method"].replace("\n", " ")
        print(f"  {name:<32} {e['P']:>7.4f} {e['R']:>7.4f} {e['F1']:>7.4f} {e['latency']:>10}        —")
    print(f"  {'─'*68}")
    for r in all_results:
        lat = f"{r['avg_latency_ms']:.0f}ms"
        print(f"  {r['model']:<32} {r['P']:>7.4f} {r['R']:>7.4f} {r['F1']:>7.4f} "
              f"{lat:>10} {r['unclean_pct']:>8.1f}%")

    print_cost_table(all_results)

    # ── Save CSV ─────────────────────────────────────────────────────────────
    rows = []
    for r in all_results:
        row = {k: r[k] for k in ("model", "n_pairs", "P", "R", "F1",
                                   "avg_latency_ms", "unclean_pct",
                                   "total_prompt_tokens", "total_output_tokens")}
        row["cost_per_1k_gpt4omini"] = r["cost_report"]["gpt-4o-mini"]["cost_per_1k_usd"]
        row["cost_per_1k_gemini"]    = r["cost_report"]["gemini-1.5-flash"]["cost_per_1k_usd"]
        for cat, v in r["per_cat"].items():
            row[f"acc_{cat}"] = v["acc"]
            row[f"F1_{cat}"]  = v["F1"]
        rows.append(row)

    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"\nResults saved: {args.output}")

    # ── Charts ───────────────────────────────────────────────────────────────
    print("\nGenerating charts...")
    plot_comparison(all_results, "chart_llm_vs_all.png")
    plot_cost_vs_f1(all_results, "chart_cost_vs_f1.png")
    print("\nDone.\n")


if __name__ == "__main__":
    main()