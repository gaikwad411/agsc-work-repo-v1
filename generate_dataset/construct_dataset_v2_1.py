"""
construct_dataset_v2_1.py - Stage 1: same method as v2, doubled size
=====================================================================

WHAT IS UNCHANGED (so results stay comparable with the 800-pair dataset)
  - Prompts, models (gpt-4o-mini, text-embedding-3-small) and temperatures
  - Cosine filters: A < 0.65, B >= 0.65, C < 0.40, D >= 0.65
  - Seed order (sequential, i % n_seeds) and the (seed, query) dedup rule
  - Output files cat_A.csv ... cat_D.csv with the same columns

WHAT IS ADDED (does not change which pairs are kept)
  1. Target per category is configurable; default 400 (= 1,600 pairs).
  2. EVERY generated candidate is logged to candidates_all.csv, including the
     ones the cosine filter rejected, with a `kept` flag and a `reject_reason`.
     This gives the natural cosine distribution for free (used in Stage 2).
  3. Embeddings are cached in memory, so each seed is embedded once instead
     of once per candidate (fewer API calls, identical similarity values).
  4. API calls retry with backoff instead of crashing a long run.
  5. run_meta.json records thresholds, attempts and acceptance rates per category.
  6. MAX_ATTEMPTS is configurable (default 500, as in v2).

Usage
  python construct_dataset_v2_1.py                 # 400 per category -> 1,600 pairs
  python construct_dataset_v2_1.py --target 200    # reproduce the 800-pair setup
  python construct_dataset_v2_1.py --max-attempts 800

Requires OPENAI_API_KEY in .env and seeds.json in the working directory.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
from dotenv import load_dotenv

client = None  # created in main(); kept global so the original function shapes stay intact

EMBED_MODEL = "text-embedding-3-small"
GEN_MODEL = "gpt-4o-mini"

# Same thresholds as v2
THRESHOLDS = {
    "A": ("<", 0.65),
    "B": (">=", 0.65),
    "C": ("<", 0.40),
    "D": (">=", 0.65),
}
LABELS = {"A": True, "B": True, "C": False, "D": False}


# ═══════════════════════════════════════════════════════════════════════════
# DATASET FOLDER (unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def get_next_dataset_folder(base_path="datasets"):
    os.makedirs(base_path, exist_ok=True)
    nums = []
    for d in os.listdir(base_path):
        if os.path.isdir(os.path.join(base_path, d)) and d.startswith("dataset_"):
            try:
                nums.append(int(d.split("_")[1]))
            except (IndexError, ValueError):
                continue
    new_folder = os.path.join(base_path, f"dataset_{max(nums) + 1 if nums else 1}")
    os.makedirs(new_folder)
    return new_folder


# ═══════════════════════════════════════════════════════════════════════════
# API HELPERS - retry with backoff (method unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def with_retry(fn, *args, retries=5, **kwargs):
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # rate limits, timeouts, transient 5xx
            wait = 2 ** attempt
            print(f"    API error ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"API call failed after {retries} retries")


@lru_cache(maxsize=None)
def get_embedding(text):
    """Cached: identical text -> identical embedding, so similarities are unchanged."""
    response = with_retry(client.embeddings.create, model=EMBED_MODEL, input=text)
    return tuple(response.data[0].embedding)


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def compute_similarity(q1, q2):
    return cosine_sim(get_embedding(q1), get_embedding(q2))


def build_record(q1, q2, label, category, sim):
    return {
        "query_a": q1,
        "query_b": q2,
        "intent_equivalent": label,
        "category": category,
        "cosine_similarity": round(sim, 4),
        "source": "gpt-4o-mini-generated",
    }


# ═══════════════════════════════════════════════════════════════════════════
# GPT GENERATION - prompts and temperatures copied verbatim from v2
# ═══════════════════════════════════════════════════════════════════════════

PROMPTS = {
    "A": ("""
Given query:
"{seed}"

Generate {n} queries that:
- Have EXACT same intent
- Use very different wording
- Avoid same keywords — use synonyms and rephrasings only

Return JSON:
{{"queries": ["..."]}}
""", 1.0),
    "B": ("""
Given query:
"{seed}"

Generate {n} paraphrases:
- Same intent
- Similar wording, only minor changes

Return JSON:
{{"queries": ["..."]}}
""", 0.7),
    "C": ("""
Given query:
"{seed}"

Generate {n} queries that:
- Have completely different intent
- Are about a different topic entirely
- Are not semantically similar at all

Return JSON:
{{"queries": ["..."]}}
""", 0.9),
    "D": ("""
Given query:
"{seed}"

Generate {n} queries that:
- Use very similar words and structure
- But have a DIFFERENT intent or action
- Example: "cancel order" vs "return order" — same words but different action

Return JSON:
{{"queries": ["..."]}}
""", 0.9),
}


def generate(category, seed, n=5):
    template, temperature = PROMPTS[category]
    res = with_retry(
        client.chat.completions.create,
        model=GEN_MODEL,
        messages=[{"role": "user", "content": template.format(seed=seed, n=n)}],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    try:
        queries = json.loads(res.choices[0].message.content)["queries"]
        return [q for q in queries if isinstance(q, str) and q.strip()]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []


def passes(category, sim):
    op, thr = THRESHOLDS[category]
    return sim < thr if op == "<" else sim >= thr


# ═══════════════════════════════════════════════════════════════════════════
# BUILD ONE CATEGORY - same loop as v2, plus candidate logging
# ═══════════════════════════════════════════════════════════════════════════

CANDIDATE_FIELDS = ["category", "attempt", "seed_index", "query_a", "query_b",
                    "intent_equivalent", "cosine_similarity", "kept", "reject_reason"]


def build_category(category, seed_queries, target, max_attempts, cand_writer):
    records, seen = [], set()
    i = attempts = n_candidates = n_dup = n_band = 0

    while len(records) < target and attempts < max_attempts:
        seed_idx = i % len(seed_queries)
        seed = seed_queries[seed_idx]
        queries = generate(category, seed)
        attempts += 1

        for q in queries:
            n_candidates += 1
            key = (seed.strip().lower(), q.strip().lower())
            row = {"category": category, "attempt": attempts, "seed_index": seed_idx,
                   "query_a": seed, "query_b": q, "intent_equivalent": LABELS[category],
                   "cosine_similarity": "", "kept": False, "reject_reason": ""}

            if key in seen:
                n_dup += 1
                row["reject_reason"] = "duplicate"
                cand_writer.writerow(row)
                continue
            seen.add(key)

            # v2 stops evaluating the remaining candidates once the target is hit;
            # log them as unevaluated so the candidate file stays complete.
            if len(records) >= target:
                row["reject_reason"] = "target_reached"
                cand_writer.writerow(row)
                continue

            sim = compute_similarity(seed, q)
            row["cosine_similarity"] = round(sim, 4)
            if passes(category, sim):
                records.append(build_record(seed, q, LABELS[category], category, sim))
                row["kept"] = True
            else:
                n_band += 1
                row["reject_reason"] = "outside_cosine_band"
            cand_writer.writerow(row)

        i += 1
        if attempts % 10 == 0:
            print(f"  Cat {category}: {len(records)}/{target} kept after {attempts} attempts")

    evaluated = len(records) + n_band
    stats = {
        "target": target,
        "kept": len(records),
        "attempts": attempts,
        "candidates_generated": n_candidates,
        "duplicates": n_dup,
        "rejected_outside_band": n_band,
        "acceptance_rate": round(len(records) / evaluated, 4) if evaluated else None,
        "seeds_used": min(i, len(seed_queries)),
    }
    if len(records) < target:
        print(f"  WARNING: Cat {category} - only {len(records)}/{target} after "
              f"{attempts} attempts. Rerun with a higher --max-attempts.")
    return records, stats


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def load_seed_queries(path="seeds.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("seed_queries", [])


def main():
    global client
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=400, help="pairs per category")
    p.add_argument("--max-attempts", type=int, default=500)
    p.add_argument("--seeds", default="seeds.json")
    args = p.parse_args()

    load_dotenv()
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    seed_queries = load_seed_queries(args.seeds)
    if not seed_queries:
        raise ValueError(f"No seed queries found in {args.seeds}")
    print(f"Loaded {len(seed_queries)} seed queries")

    folder = get_next_dataset_folder()
    print(f"Saving dataset to: {folder}\n")

    meta = {
        "script": "construct_dataset_v2_1.py",
        "started": datetime.now().isoformat(timespec="seconds"),
        "gen_model": GEN_MODEL, "embed_model": EMBED_MODEL,
        "thresholds": {k: f"{op} {t}" for k, (op, t) in THRESHOLDS.items()},
        "target_per_category": args.target, "max_attempts": args.max_attempts,
        "n_seeds": len(seed_queries), "categories": {},
    }

    cand_path = os.path.join(folder, "candidates_all.csv")
    with open(cand_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for cat in ["A", "B", "C", "D"]:
            print(f"Generating Category {cat} ...")
            records, stats = build_category(cat, seed_queries, args.target,
                                            args.max_attempts, writer)
            fh.flush()
            pd.DataFrame(records).to_csv(os.path.join(folder, f"cat_{cat}.csv"), index=False)
            meta["categories"][cat] = stats
            print(f"  Saved {stats['kept']} pairs | acceptance rate "
                  f"{stats['acceptance_rate']} | attempts {stats['attempts']}\n")

    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["embedding_calls"] = get_embedding.cache_info().currsize
    with open(os.path.join(folder, "run_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print("Summary")
    for cat, s in meta["categories"].items():
        op, thr = THRESHOLDS[cat]
        print(f"  Cat {cat}: {s['kept']:4d} kept | cosine {op} {thr} | "
              f"acceptance {s['acceptance_rate']} | seeds used {s['seeds_used']}")
    total = sum(s["kept"] for s in meta["categories"].values())
    print(f"  Total: {total} pairs\n  Candidates log: {cand_path}")


if __name__ == "__main__":
    main()