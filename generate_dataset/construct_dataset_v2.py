import os
import json
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from datetime import datetime
from openai import OpenAI

# -------------------------------
# Setup
# -------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


import os

def get_next_dataset_folder(base_path="datasets"):
    # Ensure base folder exists
    os.makedirs(base_path, exist_ok=True)

    # Get existing dataset folders
    existing = [
        d for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d)) and d.startswith("dataset_")
    ]

    # Extract numbers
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


# -------------------------------
# Embedding utils
# -------------------------------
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


# -------------------------------
# Helper
# -------------------------------
def get_timestamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def build_record(q1, q2, label, category):
    sim = compute_similarity(q1, q2)
    return {
        "query_a": q1,
        "query_b": q2,
        "intent_equivalent": label,
        "category": category,
        "cosine_similarity": round(sim, 4),
        "source": "gpt-4o-mini-generated"
    }


# =========================================================
# CATEGORY A → SAME intent, LOW similarity
# =========================================================
def generate_category_a(seed, n=5):
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Have EXACT same intent
- Use very different wording
- Avoid same keywords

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


def build_category_a(seed_queries, target=20):
    records = []
    LOW_SIM = 0.65
    i = 0

    while len(records) < target:
        seed = seed_queries[i % len(seed_queries)]
        queries = generate_category_a(seed)

        for q in queries:
            sim = compute_similarity(seed, q)

            if sim < LOW_SIM:
                records.append(build_record(seed, q, True, "A"))

                if len(records) >= target:
                    break

        i += 1

    return records


# =========================================================
# CATEGORY B → SAME intent, HIGH similarity
# =========================================================
def generate_category_b(seed, n=5):
    prompt = f"""
Given query:
"{seed}"

Generate {n} paraphrases:
- Same intent
- Similar wording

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


def build_category_b(seed_queries, target=20):
    records = []
    HIGH_SIM = 0.65
    i = 0

    while len(records) < target:
        seed = seed_queries[i % len(seed_queries)]
        queries = generate_category_b(seed)

        for q in queries:
            sim = compute_similarity(seed, q)

            if sim >= HIGH_SIM:
                records.append(build_record(seed, q, True, "B"))

                if len(records) >= target:
                    break

        i += 1

    return records


# =========================================================
# CATEGORY C → DIFFERENT intent, LOW similarity
# =========================================================
def generate_category_c(seed, n=5):
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Have completely different intent
- Are not semantically similar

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


def build_category_c(seed_queries, target=20):
    records = []
    LOW_SIM = 0.4
    i = 0

    while len(records) < target:
        seed = seed_queries[i % len(seed_queries)]
        queries = generate_category_c(seed)

        for q in queries:
            sim = compute_similarity(seed, q)

            if sim < LOW_SIM:
                records.append(build_record(seed, q, False, "C"))

                if len(records) >= target:
                    break

        i += 1

    return records


# =========================================================
# CATEGORY D → DIFFERENT intent, HIGH similarity
# =========================================================
def generate_category_d(seed, n=5):
    prompt = f"""
Given query:
"{seed}"

Generate {n} queries that:
- Look very similar
- But have DIFFERENT intent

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


def build_category_d(seed_queries, target=20):
    records = []
    HIGH_SIM = 0.65
    i = 0

    while len(records) < target:
        seed = seed_queries[i % len(seed_queries)]
        queries = generate_category_d(seed)

        for q in queries:
            sim = compute_similarity(seed, q)

            if sim >= HIGH_SIM:
                records.append(build_record(seed, q, False, "D"))

                if len(records) >= target:
                    break

        i += 1

    return records

def load_seed_queries(file_path="seeds.json"):
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
            return data.get("seed_queries", [])
    except Exception as e:
        print(f"Error loading seeds file: {e}")
        return []
    

# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    # ✅ Load seeds from JSON
    seed_queries = load_seed_queries()

    if not seed_queries:
        raise ValueError("No seed queries found in seeds.json")

    # ✅ Create dataset folder
    dataset_folder = get_next_dataset_folder()

    print(f"\nSaving dataset to: {dataset_folder}\n")

    print("Generating Category A...")
    df_A = pd.DataFrame(build_category_a(seed_queries, 20))
    df_A.to_csv(os.path.join(dataset_folder, "cat_A.csv"), index=False)

    print("Generating Category B...")
    df_B = pd.DataFrame(build_category_b(seed_queries, 20))
    df_B.to_csv(os.path.join(dataset_folder, "cat_B.csv"), index=False)

    print("Generating Category C...")
    df_C = pd.DataFrame(build_category_c(seed_queries, 20))
    df_C.to_csv(os.path.join(dataset_folder, "cat_C.csv"), index=False)

    print("Generating Category D...")
    df_D = pd.DataFrame(build_category_d(seed_queries, 20))
    df_D.to_csv(os.path.join(dataset_folder, "cat_D.csv"), index=False)

    print("\nAll datasets generated successfully!")