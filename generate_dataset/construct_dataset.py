import os
import json
import pandas as pd
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from paraphrase_generator import generate_paraphrase_pairs

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

# -------------------------------
# Embedding model
# -------------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')


# -------------------------------
# Similarity
# -------------------------------
def compute_embedding_similarity(query_a, query_b):
    emb_a = model.encode([query_a])
    emb_b = model.encode([query_b])
    return float(cosine_similarity(emb_a, emb_b)[0][0])


# -------------------------------
# Record builder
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
# Dataset generator (TARGET BASED)
# -------------------------------
def generate_category_a_dataset(seed_queries, target_size=200, n_per_seed=5):
    records = []
    i = 0

    while len(records) < target_size:
        seed = seed_queries[i % len(seed_queries)]
        print(f"[{len(records)}/{target_size}] Processing: {seed}")

        paraphrases = generate_paraphrase_pairs(seed, n=n_per_seed)

        if not paraphrases:
            print("Skipping due to empty response")
            i += 1
            continue

        for para in paraphrases:
            record = build_record(
                seed,
                para,
                intent_label=True,
                category="A"
            )
            records.append(record)

            # Stop exactly at target
            if len(records) >= target_size:
                break

        i += 1

    return records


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
        target_size=200,   # 🔥 ensures ~200 records
        n_per_seed=5
    )

    print(f"Generated {len(records)} records")

    df = pd.DataFrame(records)

    df.to_csv("agsc_eval_dataset_v1.csv", index=False)
    df.to_json("agsc_eval_dataset_v1.json", orient="records", indent=2)

    print("Dataset saved successfully!")