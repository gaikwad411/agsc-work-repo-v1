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

    records = generate_category_a_dataset(
        seed_queries,
        target_size=20
    )

    print(f"Generated {len(records)} records")

    df = pd.DataFrame(records)

    file_timestamp = get_filename_timestamp()

    df.to_csv("agsc_eval_dataset_v1_"+file_timestamp+".csv", index=False)
    df.to_json("agsc_eval_dataset_v1_"+file_timestamp+".json", orient="records", indent=2)

    print("Dataset saved successfully!")