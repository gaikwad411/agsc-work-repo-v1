"""
build_public_pairs.py - Stage 2b: human-labeled pairs from CLINC150 / Banking77
===============================================================================

Builds query pairs from public intent-classification datasets, where every
query carries a HUMAN-assigned intent label. No GPT generation, no cosine
filtering.

Pair types
  positive       two different queries with the SAME intent       -> intent_equivalent = True
  hard_negative  different intents, SAME domain                   -> False
  easy_negative  different domains (CLINC150 only)                -> False
Pairs are sampled uniformly at random (intents and domains balanced); nothing is
selected by embedding similarity.

Categories are assigned AFTER cosine is computed, using the same 0.65 line as
before, only to name the cells (nothing is dropped):
  same intent  & cos <  0.65 -> A      same intent  & cos >= 0.65 -> B
  diff intent  & cos <  0.65 -> C      diff intent  & cos >= 0.65 -> D

Each pair is also tagged `cacheable`: False when either query's answer depends
on the user's own account, device, location or the current time (e.g. CLINC
"balance", "weather", "alarm"). Use --cacheable-only to drop those pairs.

Output: datasets/<next dataset_N>/cat_A.csv ... cat_D.csv (+ extra columns)
        and build_meta.json. Evaluate with evaluate_agsc_v5.py unchanged.

Data files (downloaded automatically into --data-dir if missing)
  CLINC150 : data_full.json, domains.json  (github.com/clinc/oos-eval)
  Banking77: train.csv, test.csv           (github.com/PolyAI-LDN/task-specific-datasets)

Usage
  python build_public_pairs.py --source clinc
  python build_public_pairs.py --source banking77
  python build_public_pairs.py --source clinc --n-pos 1000 --n-hard 700 --n-easy 300
  python build_public_pairs.py --source clinc --cacheable-only
  python build_public_pairs.py --source banking77 --questions-only

Embeddings: OpenAI text-embedding-3-small (OPENAI_API_KEY in .env), batched and
cached on disk in --data-dir, so reruns cost nothing.
"""

import argparse
import csv
import json
import os
import random
import time
import re
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

EMBED_MODEL = "text-embedding-3-small"
CUT = 0.65

URLS = {
    "data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "domains.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json",
    "train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}

# CLINC domains that are chit-chat or about the assistant itself: not cache targets.
CLINC_EXCLUDED_DOMAINS = {"small_talk", "meta"}

# CLINC intents whose answer depends on the user's account, device, location,
# or the current time - a real cache should not serve these. Heuristic list;
# documented so it can be reported in the paper.
CLINC_NON_CACHEABLE = {
    # personal account / status
    "balance", "bill_balance", "bill_due", "transactions", "spending_history",
    "rewards_balance", "credit_limit", "credit_score", "application_status",
    "order_status", "expiration_date", "payday", "income", "pto_balance",
    "pto_used", "pto_request_status", "min_payment", "last_maintenance",
    "oil_change_when", "tire_pressure", "mpg", "gas", "user_name",
    # live / time / location dependent
    "weather", "time", "date", "traffic", "directions", "distance",
    "current_location", "flight_status", "exchange_rate", "how_busy",
    "next_holiday", "travel_alert",
    # device actions and personal lists
    "alarm", "timer", "reminder", "reminder_update", "calendar", "calendar_update",
    "meeting_schedule", "schedule_meeting", "todo_list", "todo_list_update",
    "shopping_list", "shopping_list_update", "make_call", "text", "play_music",
    "next_song", "update_playlist", "what_song", "smart_home", "find_phone",
    "share_location", "sync_device",
    # transactional actions
    "transfer", "pay_bill", "freeze_account", "pin_change", "report_fraud",
    "report_lost_card", "book_flight", "book_hotel", "car_rental",
    "restaurant_reservation", "cancel_reservation", "confirm_reservation",
    "order", "uber", "roll_dice", "flip_coin", "calculator", "pto_request",
    "schedule_maintenance", "order_checks", "new_card", "credit_limit_change",
    "redeem_rewards", "travel_notification", "rollover_401k", "direct_deposit",
}


# Question-form heuristic for --questions-only. CLINC is lowercase without
# punctuation, so leading words are used as well as a trailing "?". Indirect
# questions ("i want to know how ...") also count.
_QUESTION_START = re.compile(
    r"^(what|whats|what's|how|why|when|where|who|whom|whose|which|is|are|am|was|were|"
    r"do|does|did|can|could|would|should|will|shall|may|might|have|has|had|any|"
    r"tell me|explain|i want to know|i'd like to know|i would like to know|"
    r"i need to know|i wonder|please tell me)\b",
    re.IGNORECASE,
)


def is_question(text):
    t = text.strip()
    return t.endswith("?") or bool(_QUESTION_START.match(t))


# ═══════════════════════════════════════════════════════════════════════════
# LOADING
# ═══════════════════════════════════════════════════════════════════════════

def ensure_file(data_dir, name):
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(URLS[name], path)
    return path


def load_clinc(data_dir):
    with open(ensure_file(data_dir, "data_full.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    with open(ensure_file(data_dir, "domains.json"), encoding="utf-8") as fh:
        domains = json.load(fh)
    intent_to_domain = {i: d for d, intents in domains.items() for i in intents}
    rows = []
    for split in ("train", "val", "test"):          # all in-scope splits; oos_* excluded
        for text, intent in data[split]:
            dom = intent_to_domain.get(intent)
            if dom is None or dom in CLINC_EXCLUDED_DOMAINS:
                continue
            rows.append({"text": text.strip(), "intent": intent, "domain": dom,
                         "cacheable": intent not in CLINC_NON_CACHEABLE})
    return pd.DataFrame(rows).drop_duplicates(["text", "intent"])


def load_banking77(data_dir):
    frames = []
    for name in ("train.csv", "test.csv"):
        df = pd.read_csv(ensure_file(data_dir, name))
        frames.append(df.rename(columns={"category": "intent"}))
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df["domain"] = "banking"
    df["cacheable"] = True   # customer-support FAQ intents; answers are policy text
    return df.drop_duplicates(["text", "intent"])


# ═══════════════════════════════════════════════════════════════════════════
# PAIR SAMPLING (uniform; no embedding-based selection)
# ═══════════════════════════════════════════════════════════════════════════

def sample_pairs(df, n_pos, n_hard, n_easy, rng):
    by_intent = {i: g.to_dict("records") for i, g in df.groupby("intent")}
    intents_by_domain = {d: sorted(g["intent"].unique()) for d, g in df.groupby("domain")}
    intents = sorted(by_intent)
    domains = sorted(d for d, its in intents_by_domain.items() if len(its) >= 2)

    pairs, seen = [], set()

    def add(a, b, ptype):
        if a["text"].lower() == b["text"].lower():
            return False
        key = tuple(sorted((a["text"].lower(), b["text"].lower())))
        if key in seen:
            return False
        seen.add(key)
        if rng.random() < 0.5:
            a, b = b, a
        pairs.append({
            "query_a": a["text"], "query_b": b["text"],
            "intent_equivalent": a["intent"] == b["intent"],
            "pair_type": ptype,
            "intent_a": a["intent"], "intent_b": b["intent"],
            "domain_a": a["domain"], "domain_b": b["domain"],
            "cacheable": bool(a["cacheable"] and b["cacheable"]),
            "both_questions": bool(a["is_question"] and b["is_question"]),
        })
        return True

    def fill(n, draw, ptype):
        made = tries = 0
        while made < n and tries < n * 50:
            tries += 1
            a, b = draw()
            made += add(a, b, ptype)
        if made < n:
            print(f"  NOTE: only {made}/{n} {ptype} pairs could be made")

    def draw_pos():
        intent = rng.choice(intents)
        a, b = rng.sample(by_intent[intent], 2)
        return a, b

    def draw_hard():
        dom = rng.choice(domains)
        i1, i2 = rng.sample(intents_by_domain[dom], 2)
        return rng.choice(by_intent[i1]), rng.choice(by_intent[i2])

    def draw_easy():
        d1, d2 = rng.sample(sorted(intents_by_domain), 2)
        i1, i2 = rng.choice(intents_by_domain[d1]), rng.choice(intents_by_domain[d2])
        return rng.choice(by_intent[i1]), rng.choice(by_intent[i2])

    fill(n_pos, draw_pos, "positive")
    fill(n_hard, draw_hard, "hard_negative")
    if n_easy and len(intents_by_domain) >= 2:
        fill(n_easy, draw_easy, "easy_negative")
    elif n_easy:
        print("  NOTE: single-domain dataset; easy negatives skipped")
    return pd.DataFrame(pairs)


# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDINGS (batched, disk-cached)
# ═══════════════════════════════════════════════════════════════════════════

def embed_texts(texts, data_dir, fake=False):
    cache_path = os.path.join(data_dir, f"embeddings_{EMBED_MODEL}.json")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    todo = sorted(set(texts) - set(cache))
    print(f"Embeddings: {len(set(texts))} unique texts, {len(todo)} new")

    if todo and fake:
        # Offline test mode only: deterministic random vectors. Never use for results.
        for t in todo:
            v = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=64)
            cache[t] = v.tolist()
    elif todo:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        for start in range(0, len(todo), 500):
            batch = todo[start:start + 500]
            for attempt in range(5):
                try:
                    res = client.embeddings.create(model=EMBED_MODEL, input=batch)
                    break
                except Exception as e:
                    wait = 2 ** attempt
                    print(f"  API error ({type(e).__name__}); retry in {wait}s")
                    time.sleep(wait)
            else:
                raise RuntimeError("Embedding API failed after 5 retries")
            for t, item in zip(batch, res.data):
                cache[t] = item.embedding
            print(f"  embedded {min(start + 500, len(todo))}/{len(todo)}")
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
    return cache


def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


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


def main():
    p = argparse.ArgumentParser(description="Build human-labeled pairs from CLINC150 / Banking77")
    p.add_argument("--source", choices=["clinc", "banking77"], required=True)
    p.add_argument("--n-pos", type=int, default=800, help="same-intent pairs")
    p.add_argument("--n-hard", type=int, default=None,
                   help="same-domain different-intent pairs (default: 600 clinc, 800 banking77)")
    p.add_argument("--n-easy", type=int, default=None,
                   help="cross-domain pairs (default: 200 clinc, 0 banking77)")
    p.add_argument("--cacheable-only", action="store_true")
    p.add_argument("--questions-only", action="store_true",
                   help="keep only question-form utterances (sensitivity check)")
    p.add_argument("--data-dir", default="public_data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fake-embeddings", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    n_hard = args.n_hard if args.n_hard is not None else (600 if args.source == "clinc" else 800)
    n_easy = args.n_easy if args.n_easy is not None else (200 if args.source == "clinc" else 0)
    rng = random.Random(args.seed)

    queries = load_clinc(args.data_dir) if args.source == "clinc" else load_banking77(args.data_dir)
    queries["is_question"] = queries["text"].apply(is_question)
    print(f"Question-form utterances: {queries['is_question'].mean():.0%}")
    if args.cacheable_only:
        queries = queries[queries["cacheable"]]
    if args.questions_only:
        queries = queries[queries["is_question"]]
    print(f"{args.source}: {len(queries)} queries, {queries['intent'].nunique()} intents, "
          f"{queries['domain'].nunique()} domains")

    pairs = sample_pairs(queries, args.n_pos, n_hard, n_easy, rng)
    emb = embed_texts(list(pairs["query_a"]) + list(pairs["query_b"]),
                      args.data_dir, fake=args.fake_embeddings)
    pairs["cosine_similarity"] = [round(cosine(emb[a], emb[b]), 4)
                                  for a, b in zip(pairs["query_a"], pairs["query_b"])]
    pairs["category"] = [
        ("A" if c < CUT else "B") if same else ("D" if c >= CUT else "C")
        for same, c in zip(pairs["intent_equivalent"], pairs["cosine_similarity"])
    ]
    pairs["source"] = args.source + ("-fake-emb" if args.fake_embeddings else "")

    out = next_dataset_folder()
    cols = ["query_a", "query_b", "intent_equivalent", "category", "cosine_similarity",
            "source", "pair_type", "intent_a", "intent_b", "domain_a", "domain_b", "cacheable",
            "both_questions"]
    for c in "ABCD":
        pairs.loc[pairs["category"] == c, cols].to_csv(
            os.path.join(out, f"cat_{c}.csv"), index=False, quoting=csv.QUOTE_MINIMAL)

    xtab = pd.crosstab(pairs["pair_type"], pairs["category"])
    pos = pairs["intent_equivalent"]
    hard = pairs["pair_type"] == "hard_negative"
    meta = {
        "script": "build_public_pairs.py", "created": datetime.now().isoformat(timespec="seconds"),
        "source": args.source, "seed": args.seed, "embed_model": EMBED_MODEL,
        "fake_embeddings": args.fake_embeddings, "cacheable_only": args.cacheable_only,
        "questions_only": args.questions_only,
        "cosine_cut_for_naming": CUT,
        "n_queries": int(len(queries)), "n_intents": int(queries["intent"].nunique()),
        "n_domains": int(queries["domain"].nunique()),
        "pairs_written": int(len(pairs)),
        "pair_type_counts": pairs["pair_type"].value_counts().to_dict(),
        "category_sizes": pairs["category"].value_counts().sort_index().to_dict(),
        "pair_type_x_category": {k: {kk: int(vv) for kk, vv in v.items()}
                                 for k, v in xtab.to_dict(orient="index").items()},
        "natural_catA_rate": float((pairs.loc[pos, "category"] == "A").mean()),
        "natural_catD_rate_hard_negatives": float((pairs.loc[hard, "category"] == "D").mean())
        if hard.any() else None,
        "cacheable_share": float(pairs["cacheable"].mean()),
        "both_questions_share": float(pairs["both_questions"].mean()),
    }
    with open(os.path.join(out, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nPairs written: {len(pairs)} -> {out}")
    print("\nPair type (rows) vs. category (columns):")
    print(xtab.to_string())
    print(f"\nSame-intent pairs below {CUT} (natural Cat A rate): {meta['natural_catA_rate']:.1%}")
    if meta["natural_catD_rate_hard_negatives"] is not None:
        print(f"Same-domain different-intent pairs at/above {CUT} (natural Cat D rate): "
              f"{meta['natural_catD_rate_hard_negatives']:.1%}")
    print(f"Cacheable pairs: {meta['cacheable_share']:.1%}")
    if args.fake_embeddings:
        print("\n*** FAKE EMBEDDINGS - test run only, do not use these numbers ***")
    print(f"\nNext: python evaluate_agsc_v5.py {os.path.basename(out)} --extractor yake --alpha-sweep")


if __name__ == "__main__":
    main()