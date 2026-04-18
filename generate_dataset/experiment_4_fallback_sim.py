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
# Structured extraction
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
# Gated Similarity
# -------------------------------
def fallback_similarity(sim_full, sim_struct,
                        T_full=0.7,
                        T_struct=0.6,
                        alpha=0.2,
                        beta=0.8):
    """
    Step 1: Try full embedding (high confidence)
    Step 2: If fail, try structured fallback
    Step 3: If both fail → reject
    """

    # ✅ Step 1: Strong semantic match
    if sim_full >= T_full:
        return sim_full  # high confidence hit

    # 🔁 Step 2: Fallback using structured
    if sim_struct >= T_struct:
        return alpha * sim_full + beta * sim_struct

    # ❌ Step 3: Reject
    return 0.0

def gated_similarity(sim_full, sim_struct,
                     T_struct=0.6,
                     T_full_min=0.45,
                     alpha=0.3,
                     beta=0.7):
    """
    Step 1: Gate using structured similarity
    Step 2: Safety check using full similarity
    Step 3: Combine
    """

    if sim_struct < T_struct:
        return 0.0  # MISS

    if sim_full < T_full_min:
        return 0.0  # safety reject

    return alpha * sim_full + beta * sim_struct


# -------------------------------
# Experiment
# -------------------------------
def run_gated_experiment(file_path):

    df = pd.read_csv(file_path)

    results = []

    print("Running gated experiment...")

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

        # --- Gated similarity ---
        sim_fallback = fallback_similarity(sim_full, sim_struct)

        results.append({
            "query_a": q1,
            "query_b": q2,
            "sim_full": sim_full,
            "sim_keyword": sim_keyword,
            "sim_struct": sim_struct,
            "sim_fallback": sim_fallback
        })

        if idx % 10 == 0:
            print(f"Processed {idx}/{len(df)}")

    res_df = pd.DataFrame(results)

    # -------------------------------
    # Evaluate thresholds
    # -------------------------------
    thresholds = [0.7, 0.6, 0.5]

    print("\n=== SUMMARY ===")

    for t in thresholds:
        print(f"\n--- Threshold: {t} ---")

        summary = {
            "avg_full": res_df["sim_full"].mean(),
            "avg_keyword": res_df["sim_keyword"].mean(),
            "avg_struct": res_df["sim_struct"].mean(),
            "avg_fallback": res_df["sim_fallback"].mean(),

            "miss_full": (res_df["sim_full"] < t).mean(),
            "miss_keyword": (res_df["sim_keyword"] < t).mean(),
            "miss_struct": (res_df["sim_struct"] < t).mean(),
            "miss_fallback": (res_df["sim_fallback"] < t).mean(),
        }

        for k, v in summary.items():
            print(f"{k}: {round(v, 4)}")

    return res_df


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":

    results = run_gated_experiment("agsc_eval_dataset_v1_20260416-200955.csv")

    results.to_csv("experiment_results_gated_v1_20260416-200955_fallback.csv", index=False)

    print("\nSaved results to experiment_results_gated_v1_20260416-200955.csv")