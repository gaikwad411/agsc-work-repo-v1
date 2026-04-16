import pandas as pd
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import os

# -------------------------------
# Setup
# -------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Embedding
# -------------------------------
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(response.data[0].embedding)


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# -------------------------------
# Keyword extraction
# -------------------------------
def extract_keywords(text):
    stopwords = set([
        "the", "is", "my", "to", "a", "of", "and", "for",
        "do", "i", "need", "how", "what", "can"
    ])
    words = text.lower().split()
    return [w for w in words if w not in stopwords]


# -------------------------------
# Structured extraction (same as before)
# -------------------------------
def extract_structured(text):
    words = text.lower().split()

    action_words = ["check", "view", "see", "show", "get",
                    "reset", "change", "cancel", "book"]

    action = None
    for w in words:
        if w in action_words:
            action = w
            break

    obj = " ".join([w for w in words if w != action])

    return f"action:{action} | object:{obj}"


# -------------------------------
# Main experiment
# -------------------------------
def run_hybrid_experiment(file_path):

    df = pd.read_csv(file_path)

    results = []

    print("Running experiment...")

    for idx, row in df.iterrows():
        q1 = row["query_a"]
        q2 = row["query_b"]

        # --- Full embedding ---
        emb1 = get_embedding(q1)
        emb2 = get_embedding(q2)
        sim_full = cosine_sim(emb1, emb2)

        # --- Keyword embedding ---
        k1 = " ".join(extract_keywords(q1))
        k2 = " ".join(extract_keywords(q2))

        emb_k1 = get_embedding(k1)
        emb_k2 = get_embedding(k2)
        sim_keyword = cosine_sim(emb_k1, emb_k2)

        # --- Structured embedding ---
        s1 = extract_structured(q1)
        s2 = extract_structured(q2)

        emb_s1 = get_embedding(s1)
        emb_s2 = get_embedding(s2)
        sim_struct = cosine_sim(emb_s1, emb_s2)

        # --- Hybrid (tunable weights) ---
        alpha = 0.2
        beta = 0.8

        sim_hybrid = alpha * sim_full + beta * sim_struct

        results.append({
            "query_a": q1,
            "query_b": q2,
            "sim_full": sim_full,
            "sim_keyword": sim_keyword,
            "sim_struct": sim_struct,
            "sim_hybrid": sim_hybrid
        })

        if idx % 10 == 0:
            print(f"Processed {idx}/{len(df)}")

    res_df = pd.DataFrame(results)

    # -------------------------------
    # Evaluate at different thresholds
    # -------------------------------
    thresholds = [0.7, 0.6, 0.5]

    print("\n=== SUMMARY ===")

    for t in thresholds:
        print(f"\n--- Threshold: {t} ---")

        summary = {
            "avg_full": res_df["sim_full"].mean(),
            "avg_keyword": res_df["sim_keyword"].mean(),
            "avg_struct": res_df["sim_struct"].mean(),
            "avg_hybrid": res_df["sim_hybrid"].mean(),

            "miss_full": (res_df["sim_full"] < t).mean(),
            "miss_keyword": (res_df["sim_keyword"] < t).mean(),
            "miss_struct": (res_df["sim_struct"] < t).mean(),
            "miss_hybrid": (res_df["sim_hybrid"] < t).mean(),
        }

        for k, v in summary.items():
            print(f"{k}: {round(v, 4)}")

    return res_df


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":

    results = run_hybrid_experiment("agsc_eval_dataset_v1_20260416-200955.csv")

    results.to_csv("experiment_results_with_hybrid_2.csv", index=False)

    print("\nSaved results to experiment_results_with_hybrid_2.csv")