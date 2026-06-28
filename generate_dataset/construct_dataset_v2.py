import os
import json
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from datetime import datetime
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ═══════════════════════════════════════════════════════════════════════════
# DATASET FOLDER
# ═══════════════════════════════════════════════════════════════════════════

def get_next_dataset_folder(base_path="datasets"):
    os.makedirs(base_path, exist_ok=True)
    existing = [
        d for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d)) and d.startswith("dataset_")
    ]
    nums = []
    for d in existing:
        try:
            nums.append(int(d.split("_")[1]))
        except:
            continue
    next_num = max(nums) + 1 if nums else 1
    new_folder = os.path.join(base_path, f"dataset_{next_num}")
    os.makedirs(new_folder)
    return new_folder


# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDING UTILS
# ═══════════════════════════════════════════════════════════════════════════

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def compute_similarity(q1, q2):
    return cosine_sim(get_embedding(q1), get_embedding(q2))


# ═══════════════════════════════════════════════════════════════════════════
# FIX 1: build_record accepts precomputed sim — no second API call
# ═══════════════════════════════════════════════════════════════════════════

def build_record(q1, q2, label, category, sim):
    """
    Build a dataset record using already-computed cosine similarity.
    Original code called compute_similarity again inside build_record,
    doubling the API cost. Now sim is passed in from the caller.
    """
    return {
        "query_a": q1,
        "query_b": q2,
        "intent_equivalent": label,
        "category": category,
        "cosine_similarity": round(sim, 4),
        "source": "gpt-4o-mini-generated"
    }


# ═══════════════════════════════════════════════════════════════════════════
# GPT GENERATION — one function per category
# ═══════════════════════════════════════════════════════════════════════════

def generate_category_a(seed, n=5):
    """Same intent, very different wording — no shared keywords."""
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Have EXACT same intent
- Use very different wording
- Avoid same keywords — use synonyms and rephrasings only

Return JSON:
{{"queries": ["..."]}}
"""
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        response_format={"type": "json_object"}
    )
    try:
        return json.loads(res.choices[0].message.content)["queries"]
    except:
        return []


def generate_category_b(seed, n=5):
    """Same intent, similar wording — close paraphrases."""
    prompt = f"""
Given query:
"{seed}"

Generate {n} paraphrases:
- Same intent
- Similar wording, only minor changes

Return JSON:
{{"queries": ["..."]}}
"""
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        response_format={"type": "json_object"}
    )
    try:
        return json.loads(res.choices[0].message.content)["queries"]
    except:
        return []


def generate_category_c(seed, n=5):
    """Completely different intent and topic."""
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Have completely different intent
- Are about a different topic entirely
- Are not semantically similar at all

Return JSON:
{{"queries": ["..."]}}
"""
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        response_format={"type": "json_object"}
    )
    try:
        return json.loads(res.choices[0].message.content)["queries"]
    except:
        return []


def generate_category_d(seed, n=5):
    """Look similar on the surface but have different intent."""
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Use very similar words and structure
- But have a DIFFERENT intent or action
- Example: "cancel order" vs "return order" — same words but different action

Return JSON:
{{"queries": ["..."]}}
"""
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        response_format={"type": "json_object"}
    )
    try:
        return json.loads(res.choices[0].message.content)["queries"]
    except:
        return []


# ═══════════════════════════════════════════════════════════════════════════
# BUILD FUNCTIONS — FIX 2: deduplication, FIX 3: max_attempts guard
# ═══════════════════════════════════════════════════════════════════════════

MAX_ATTEMPTS = 500   # safety limit — stops infinite loop if threshold too strict


def build_category_a(seed_queries, target=200):
    """
    Same intent, low cosine similarity (sim < 0.65).
    FIX 1: sim passed to build_record — no double API call.
    FIX 2: seen set prevents duplicate pairs.
    FIX 3: max_attempts guard prevents infinite loop.
    """
    records  = []
    seen     = set()
    LOW_SIM  = 0.65
    i        = 0
    attempts = 0

    while len(records) < target and attempts < MAX_ATTEMPTS:
        seed    = seed_queries[i % len(seed_queries)]
        queries = generate_category_a(seed)
        attempts += 1

        for q in queries:
            key = (seed.strip().lower(), q.strip().lower())
            if key in seen:
                continue
            seen.add(key)

            sim = compute_similarity(seed, q)
            if sim < LOW_SIM:
                records.append(build_record(seed, q, True, "A", sim))
                if len(records) >= target:
                    break

        i += 1

    if len(records) < target:
        print(f"  WARNING: Cat A — only generated {len(records)}/{target} pairs "
              f"after {attempts} attempts. Consider lowering LOW_SIM threshold.")
    return records


def build_category_b(seed_queries, target=200):
    """Same intent, high cosine similarity (sim >= 0.65)."""
    records   = []
    seen      = set()
    HIGH_SIM  = 0.65
    i         = 0
    attempts  = 0

    while len(records) < target and attempts < MAX_ATTEMPTS:
        seed    = seed_queries[i % len(seed_queries)]
        queries = generate_category_b(seed)
        attempts += 1

        for q in queries:
            key = (seed.strip().lower(), q.strip().lower())
            if key in seen:
                continue
            seen.add(key)

            sim = compute_similarity(seed, q)
            if sim >= HIGH_SIM:
                records.append(build_record(seed, q, True, "B", sim))
                if len(records) >= target:
                    break

        i += 1

    if len(records) < target:
        print(f"  WARNING: Cat B — only generated {len(records)}/{target} pairs "
              f"after {attempts} attempts.")
    return records


def build_category_c(seed_queries, target=200):
    """Different intent, low cosine similarity (sim < 0.4)."""
    records  = []
    seen     = set()
    LOW_SIM  = 0.4
    i        = 0
    attempts = 0

    while len(records) < target and attempts < MAX_ATTEMPTS:
        seed    = seed_queries[i % len(seed_queries)]
        queries = generate_category_c(seed)
        attempts += 1

        for q in queries:
            key = (seed.strip().lower(), q.strip().lower())
            if key in seen:
                continue
            seen.add(key)

            sim = compute_similarity(seed, q)
            if sim < LOW_SIM:
                records.append(build_record(seed, q, False, "C", sim))
                if len(records) >= target:
                    break

        i += 1

    if len(records) < target:
        print(f"  WARNING: Cat C — only generated {len(records)}/{target} pairs "
              f"after {attempts} attempts.")
    return records


def build_category_d(seed_queries, target=200):
    """Different intent, high cosine similarity (sim >= 0.65)."""
    records   = []
    seen      = set()
    HIGH_SIM  = 0.65
    i         = 0
    attempts  = 0

    while len(records) < target and attempts < MAX_ATTEMPTS:
        seed    = seed_queries[i % len(seed_queries)]
        queries = generate_category_d(seed)
        attempts += 1

        for q in queries:
            key = (seed.strip().lower(), q.strip().lower())
            if key in seen:
                continue
            seen.add(key)

            sim = compute_similarity(seed, q)
            if sim >= HIGH_SIM:
                records.append(build_record(seed, q, False, "D", sim))
                if len(records) >= target:
                    break

        i += 1

    if len(records) < target:
        print(f"  WARNING: Cat D — only generated {len(records)}/{target} pairs "
              f"after {attempts} attempts.")
    return records


# ═══════════════════════════════════════════════════════════════════════════
# LOAD SEEDS
# ═══════════════════════════════════════════════════════════════════════════

def load_seed_queries(file_path="seeds.json"):
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
            return data.get("seed_queries", [])
    except Exception as e:
        print(f"Error loading seeds file: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    seed_queries = load_seed_queries()

    if not seed_queries:
        raise ValueError("No seed queries found in seeds.json")

    print(f"Loaded {len(seed_queries)} seed queries")

    dataset_folder = get_next_dataset_folder()
    print(f"\nSaving dataset to: {dataset_folder}\n")

    no_of_records = 200

    print("Generating Category A (same intent, low cosine)...")
    df_A = pd.DataFrame(build_category_a(seed_queries, no_of_records))
    df_A.to_csv(os.path.join(dataset_folder, "cat_A.csv"), index=False)
    print(f"  Saved {len(df_A)} pairs\n")

    print("Generating Category B (same intent, high cosine)...")
    df_B = pd.DataFrame(build_category_b(seed_queries, no_of_records))
    df_B.to_csv(os.path.join(dataset_folder, "cat_B.csv"), index=False)
    print(f"  Saved {len(df_B)} pairs\n")

    print("Generating Category C (different intent, low cosine)...")
    df_C = pd.DataFrame(build_category_c(seed_queries, no_of_records))
    df_C.to_csv(os.path.join(dataset_folder, "cat_C.csv"), index=False)
    print(f"  Saved {len(df_C)} pairs\n")

    print("Generating Category D (different intent, high cosine)...")
    df_D = pd.DataFrame(build_category_d(seed_queries, no_of_records))
    df_D.to_csv(os.path.join(dataset_folder, "cat_D.csv"), index=False)
    print(f"  Saved {len(df_D)} pairs\n")

    print("All datasets generated successfully!")
    print(f"\nSummary:")
    print(f"  Cat A: {len(df_A)} pairs — same intent, low cosine (<0.65)")
    print(f"  Cat B: {len(df_B)} pairs — same intent, high cosine (>=0.65)")
    print(f"  Cat C: {len(df_C)} pairs — diff intent, low cosine (<0.40)")
    print(f"  Cat D: {len(df_D)} pairs — diff intent, high cosine (>=0.65)")
    print(f"  Total: {len(df_A)+len(df_B)+len(df_C)+len(df_D)} pairs")