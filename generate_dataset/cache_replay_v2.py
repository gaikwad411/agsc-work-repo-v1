"""
cache_replay_v2.py - Stage 2c: nearest-neighbour cache replay on Banking77
==========================================================================

v2 changes (robustness only; results identical to v1):
  - explicit output folder:  --out dataset_9   (refuses to overwrite unless --force)
  - output folder created at the START, with run_log.txt written as it goes
  - prints working directory and absolute paths, step-by-step progress
  - embeddings saved after every batch, so an interrupted run resumes
  - any error is printed clearly and also written to run_log.txt

Simulates a real semantic cache instead of pairing queries at random:

  1. Cache   = Banking77 train split (about 10k real customer queries)
  2. Lookups = Banking77 test split  (about 3k queries, 40 per intent)
  3. For each lookup, retrieve its NEAREST cached query by cosine (top-1),
     exactly as GPTCache does, plus the next 4 for later re-ranking work.
  4. Human intent labels decide correctness:
       nearest cached query has the SAME intent      -> serving it is correct
       nearest cached query has a DIFFERENT intent   -> serving it is a wrong answer

The (lookup, nearest neighbour) pairs are saved in the usual cat_A..cat_D format,
so evaluate_agsc_v5.py and the Category D veto analysis run on them unchanged.
Category D here = the nearest neighbour has a different intent but cosine >= 0.65:
real near-miss confusions, not GPT-generated ones.

Outputs (datasets/<next dataset_N>/)
  cat_A.csv ... cat_D.csv  top-1 pairs, categories assigned post hoc (0.65 line)
  replay_curve.csv         threshold sweep: hit rate, correct / wrong hit rates
  neighbours_top5.csv      top-5 cached neighbours per lookup (for re-ranking)
  build_meta.json          counts and headline rates

Usage
  python cache_replay_v2.py --out dataset_9
  python cache_replay_v2.py --out dataset_10 --questions-only
Embeddings: text-embedding-3-small, cached in public_data/ as .npz (one-off cost:
about 13k short queries).
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

EMBED_MODEL = "text-embedding-3-small"
CUT = 0.65
URLS = {
    "train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}
_QUESTION_START = re.compile(
    r"^(what|whats|what's|how|why|when|where|who|whom|whose|which|is|are|am|was|were|"
    r"do|does|did|can|could|would|should|will|shall|may|might|have|has|had|any|"
    r"tell me|explain|i want to know|i'd like to know|i would like to know|"
    r"i need to know|i wonder|please tell me)\b", re.IGNORECASE)


LOG = None


def log(msg):
    print(msg, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


def is_question(text):
    t = text.strip()
    return t.endswith("?") or bool(_QUESTION_START.match(t))


def load_split(data_dir, name):
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        log(f"Downloading {name} -> {os.path.abspath(path)}")
        urllib.request.urlretrieve(URLS[name], path)
    df = pd.read_csv(path).rename(columns={"category": "intent"})
    df["text"] = df["text"].astype(str).str.strip()
    return df.drop_duplicates("text")


# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDINGS - batched, cached as .npz (text list + float32 matrix)
# ═══════════════════════════════════════════════════════════════════════════

def embed_all(texts, data_dir, fake=False):
    cache_path = os.path.join(data_dir, f"replay_embeddings_{EMBED_MODEL}.npz")
    cache = {}
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        cache = dict(zip(z["texts"].tolist(), z["vecs"]))
    todo = sorted(set(texts) - set(cache))
    log(f"Embeddings: {len(set(texts))} unique texts, {len(todo)} new (cache: {os.path.abspath(cache_path)})")

    def save():
        keys = list(cache)
        np.savez_compressed(cache_path, texts=np.array(keys, dtype=object),
                            vecs=np.stack([cache[k] for k in keys]))

    if todo and fake:
        for t in todo:  # offline test mode only
            cache[t] = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=64).astype(np.float32)
        save()
    elif todo:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not found. Run from the folder that contains .env")
        client = OpenAI(api_key=key)
        for start in range(0, len(todo), 500):
            batch = todo[start:start + 500]
            for attempt in range(5):
                try:
                    res = client.embeddings.create(model=EMBED_MODEL, input=batch)
                    break
                except Exception as e:
                    wait = 2 ** attempt
                    log(f"  API error ({type(e).__name__}: {e}); retry in {wait}s")
                    time.sleep(wait)
            else:
                raise RuntimeError("Embedding API failed after 5 retries")
            for t, item in zip(batch, res.data):
                cache[t] = np.asarray(item.embedding, dtype=np.float32)
            save()
            log(f"  embedded {min(start + 500, len(todo))}/{len(todo)} (saved)")
    mat = np.stack([cache[t] for t in texts]).astype(np.float32)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def next_dataset_folder(base="datasets"):
    os.makedirs(base, exist_ok=True)
    nums = []
    for d in os.listdir(base):
        if d.startswith("dataset_") and os.path.isdir(os.path.join(base, d)):
            try:
                nums.append(int(d.split("_")[1]))
            except (IndexError, ValueError):
                pass
    path = os.path.join(base, f"dataset_{max(nums) + 1 if nums else 1}")
    os.makedirs(path)
    return path


def run():
    global LOG
    p = argparse.ArgumentParser(description="Nearest-neighbour cache replay on Banking77")
    p.add_argument("--out", required=True, help="output folder name under datasets/, e.g. dataset_9")
    p.add_argument("--force", action="store_true", help="allow writing into an existing folder")
    p.add_argument("--questions-only", action="store_true")
    p.add_argument("--data-dir", default="public_data")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--fake-embeddings", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    out = os.path.join("datasets", args.out)
    if os.path.exists(out) and os.listdir(out) and not args.force:
        raise SystemExit(f"{os.path.abspath(out)} already exists and is not empty. "
                         f"Choose another --out or add --force.")
    os.makedirs(out, exist_ok=True)
    LOG = os.path.join(out, "run_log.txt")
    open(LOG, "w").close()
    log(f"Working directory : {os.getcwd()}")
    log(f"Output folder     : {os.path.abspath(out)}")
    log(f"Data folder       : {os.path.abspath(args.data_dir)}")
    log("[1/5] Loading Banking77 ...")

    cache_df = load_split(args.data_dir, "train.csv")
    look_df = load_split(args.data_dir, "test.csv")
    if args.questions_only:
        cache_df = cache_df[cache_df["text"].apply(is_question)]
        look_df = look_df[look_df["text"].apply(is_question)]
    # a lookup identical to a cached query is an exact-match hit, not a semantic one
    look_df = look_df[~look_df["text"].str.lower().isin(set(cache_df["text"].str.lower()))]
    cache_df = cache_df.reset_index(drop=True)
    look_df = look_df.reset_index(drop=True)
    log(f"Cache: {len(cache_df)} queries | Lookups: {len(look_df)} queries | "
        f"{cache_df['intent'].nunique()} intents")
    log("[2/5] Embedding cache and lookup queries ...")

    E_cache = embed_all(cache_df["text"].tolist(), args.data_dir, args.fake_embeddings)
    E_look = embed_all(look_df["text"].tolist(), args.data_dir, args.fake_embeddings)

    log("[3/5] Retrieving nearest neighbours ...")
    # top-k neighbours per lookup (blocked to keep memory modest)
    k = args.top_k
    top_idx = np.zeros((len(look_df), k), dtype=int)
    top_sim = np.zeros((len(look_df), k), dtype=np.float32)
    for s in range(0, len(look_df), 512):
        sims = E_look[s:s + 512] @ E_cache.T
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1)
        top_idx[s:s + 512] = np.take_along_axis(idx, order, axis=1)
        top_sim[s:s + 512] = np.take_along_axis(part, order, axis=1)

    look_int = look_df["intent"].to_numpy()
    cache_int = cache_df["intent"].to_numpy()
    cache_txt = cache_df["text"].to_numpy()

    # top-1 pairs in the usual format
    nn = top_idx[:, 0]
    pairs = pd.DataFrame({
        "query_a": look_df["text"],
        "query_b": cache_txt[nn],
        "intent_equivalent": look_int == cache_int[nn],
        "cosine_similarity": np.round(top_sim[:, 0], 4),
        "intent_a": look_int,
        "intent_b": cache_int[nn],
        "margin_to_2nd": np.round(top_sim[:, 0] - top_sim[:, 1], 4),
        # is any same-intent query among the top-k? (could re-ranking fix a wrong top-1?)
        "correct_in_topk": [(cache_int[top_idx[i]] == look_int[i]).any() for i in range(len(look_df))],
    })
    pairs["category"] = [
        ("A" if c < CUT else "B") if same else ("D" if c >= CUT else "C")
        for same, c in zip(pairs["intent_equivalent"], pairs["cosine_similarity"])
    ]
    pairs["source"] = "banking77-replay" + ("-fake-emb" if args.fake_embeddings else "")

    log("[4/5] Writing pair files ...")
    cols = ["query_a", "query_b", "intent_equivalent", "category", "cosine_similarity",
            "source", "intent_a", "intent_b", "margin_to_2nd", "correct_in_topk"]
    for c in "ABCD":
        pairs.loc[pairs["category"] == c, cols].to_csv(os.path.join(out, f"cat_{c}.csv"), index=False)

    # top-k neighbour file for re-ranking experiments
    rows = []
    for i in range(len(look_df)):
        for r in range(k):
            j = top_idx[i, r]
            rows.append({"lookup_id": i, "lookup": look_df["text"][i], "lookup_intent": look_int[i],
                         "rank": r + 1, "cached": cache_txt[j], "cached_intent": cache_int[j],
                         "cosine": round(float(top_sim[i, r]), 4),
                         "same_intent": look_int[i] == cache_int[j]})
    pd.DataFrame(rows).to_csv(os.path.join(out, "neighbours_top5.csv"), index=False)

    log("[5/5] Replay curve and summary ...")
    # replay curve: what a cosine-only cache does at each threshold
    same = pairs["intent_equivalent"].to_numpy()
    cos1 = pairs["cosine_similarity"].to_numpy()
    curve = []
    for t in np.round(np.arange(0.30, 0.96, 0.01), 2):
        hit = cos1 >= t
        n_hit = int(hit.sum())
        curve.append({
            "threshold": t,
            "hit_rate": hit.mean(),
            "correct_hit_rate": (hit & same).mean(),
            "wrong_hit_rate": (hit & ~same).mean(),
            "precision_of_hits": (hit & same).sum() / n_hit if n_hit else np.nan,
        })
    curve = pd.DataFrame(curve)
    curve.to_csv(os.path.join(out, "replay_curve.csv"), index=False)

    wrong_top1 = ~same
    meta = {
        "script": "cache_replay.py", "created": datetime.now().isoformat(timespec="seconds"),
        "questions_only": args.questions_only, "embed_model": EMBED_MODEL,
        "fake_embeddings": args.fake_embeddings, "cosine_cut_for_naming": CUT,
        "n_cache": int(len(cache_df)), "n_lookups": int(len(look_df)),
        "top1_wrong_intent_rate": float(wrong_top1.mean()),
        "category_sizes": pairs["category"].value_counts().sort_index().to_dict(),
        "catD_share_of_lookups": float((pairs["category"] == "D").mean()),
        "wrong_top1_with_correct_in_topk": float(pairs.loc[wrong_top1, "correct_in_topk"].mean())
        if wrong_top1.any() else None,
        "most_confused_intent_pairs": (
            pairs.loc[pairs["category"] == "D"]
            .groupby(["intent_a", "intent_b"]).size().sort_values(ascending=False)
            .head(15).reset_index().rename(columns={0: "n"}).to_dict(orient="records")),
    }
    with open(os.path.join(out, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)

    log(f"\nTop-1 neighbour has the WRONG intent: {meta['top1_wrong_intent_rate']:.1%} of lookups")
    log(f"Category sizes (0.65 line): {meta['category_sizes']}")
    log(f"Category D (wrong intent, cosine >= {CUT}): {meta['catD_share_of_lookups']:.1%} of lookups")
    if meta["wrong_top1_with_correct_in_topk"] is not None:
        log(f"Wrong top-1 where a correct match is in the top-{k}: "
              f"{meta['wrong_top1_with_correct_in_topk']:.1%}")
    log("\nCosine-only cache at selected thresholds:")
    show = curve[curve["threshold"].isin([0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9])]
    log(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log("\nMost confused intent pairs (Category D):")
    for r in meta["most_confused_intent_pairs"][:8]:
        log(f"  {r['n']:3d}  {r['intent_a']}  ->  {r['intent_b']}")
    if args.fake_embeddings:
        log("\n*** FAKE EMBEDDINGS - test run only ***")
    log(f"\nDONE. Saved to {os.path.abspath(out)}")


def main():
    try:
        run()
    except SystemExit:
        raise
    except Exception:
        msg = traceback.format_exc()
        log("\n*** FAILED ***\n" + msg)
        sys.exit(1)


if __name__ == "__main__":
    main()