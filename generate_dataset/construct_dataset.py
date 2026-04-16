import os
import json
import pandas as pd
import numpy as np
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
from category_a import generate_paraphrase_pairs, generate_low_similarity_paraphrases


# -------------------------------
# Load environment variables
# -------------------------------

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# OpenAI Embeddings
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


def compute_embedding_similarity(query_a, query_b):
    emb_a = get_embedding(query_a)
    emb_b = get_embedding(query_b)
    return cosine_sim(emb_a, emb_b)


# -------------------------------
# Build dataset record
# -------------------------------
def build_record(query_a, query_b, intent_label,
                 category, anchors_a=None, anchors_b=None):
    sim = compute_embedding_similarity(query_a, query_b)
    return {
        "query_a": query_a,
        "query_b": query_b,
        "intent_equivalent": intent_label,
        "category": category,
        "cosine_similarity": round(sim, 4),
        "anchors_a": anchors_a or [],
        "anchors_b": anchors_b or [],
        "source": "gpt-4o-mini-generated"
    }


# -------------------------------
# Dataset generator (TARGET = 200)
# -------------------------------
def generate_category_a_dataset_v2(seed_queries, target_size=200):
    records = []
    seen_pairs = set()

    LOW_SIM_THRESHOLD = 0.65
    MAX_RETRIES = 5

    def transform_seed(seed):
        """Convert seed into abstract / indirect phrasing"""
        prompt = f"""
Rewrite the following query using indirect, descriptive language.
Avoid using key domain words.

Example:
"reset password" → "regain access to my account credentials"

Query:
"{seed}"

Return only one rewritten sentence.
"""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9
        )
        return response.choices[0].message.content.strip()

    def generate_diverse_paraphrases(seed, n=5):
        """Generate lexically distant paraphrases"""
        prompt = f"""
You are generating adversarial paraphrases.

Original query:
"{seed}"

Generate {n} queries that:
- Have EXACT same intent
- Use very different wording
- Avoid reusing important words from original query
- Use indirect or descriptive phrasing

Return JSON:
{{"paraphrases": ["...", "..."]}}
"""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=1.0,
            response_format={"type": "json_object"}
        )

        try:
            data = json.loads(response.choices[0].message.content)
            return data.get("paraphrases", [])
        except:
            return []

    i = 0

    while len(records) < target_size:
        seed = seed_queries[i % len(seed_queries)]
        print(f"[{len(records)}/{target_size}] Processing: {seed}")

        # Step 1: transform seed (important)
        transformed_seed = transform_seed(seed)

        valid_pairs = []
        attempts = 0

        while len(valid_pairs) < 2 and attempts < MAX_RETRIES:
            paraphrases = generate_diverse_paraphrases(transformed_seed, n=5)

            for para in paraphrases:
                key = (seed, para)

                if key in seen_pairs:
                    continue

                sim = compute_embedding_similarity(seed, para)

                # Keep only LOW similarity but same intent
                if sim < LOW_SIM_THRESHOLD:
                    valid_pairs.append((para, sim))
                    seen_pairs.add(key)

            attempts += 1

        # Add valid records
        for para, sim in valid_pairs:
            record = {
                "query_a": seed,
                "query_b": para,
                "intent_equivalent": True,
                "category": "A_low_sim",
                "cosine_similarity": round(sim, 4),
                "anchors_a": [],
                "anchors_b": [],
                "source": "gpt-4o-mini-generated"
            }

            records.append(record)

            if len(records) >= target_size:
                break

        i += 1

    return records


def generate_category_a_dataset(seed_queries, target_size=200, n_per_seed=5):
    records = []
    i = 0
    seen_pairs = set()

    while len(records) < target_size:
        seed = seed_queries[i % len(seed_queries)]
        print(f"[{len(records)}/{target_size}] Processing: {seed}")

        paraphrases = generate_paraphrase_pairs(seed, n=n_per_seed)

        if not paraphrases:
            print("Skipping due to empty response")
            i += 1
            continue

        for para in paraphrases:
            key = (seed, para)

            # Avoid duplicates
            if key in seen_pairs:
                continue

            seen_pairs.add(key)

            record = build_record(
                seed,
                para,
                intent_label=True,
                category="A"
            )

            records.append(record)

            if len(records) >= target_size:
                break

        i += 1

    return records

from datetime import datetime

def get_filename_timestamp():
    # Returns current time as "YYYYMMDD-HHMMSS"
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":

    seed_queries = [
        "How to reset my password?",
        "Book a flight from Mumbai to Delhi",
        "What is the refund policy for cancelled orders?",
        "Find me a good Italian restaurant nearby",
        "How to apply for a credit card?",
        "Check my bank account balance",
        "Schedule a doctor appointment",
        "How to cancel my subscription?",
        "Track my online order",
        "Best hotels in Pune"
    ]

    records = generate_category_a_dataset_v2(
        seed_queries,
        target_size=20
    )

    print(f"Generated {len(records)} records")

    df = pd.DataFrame(records)

    file_timestamp = get_filename_timestamp()

    df.to_csv("agsc_eval_dataset_v1_"+file_timestamp+".csv", index=False)
    df.to_json("agsc_eval_dataset_v1_"+file_timestamp+".json", orient="records", indent=2)

    print("Dataset saved successfully!")