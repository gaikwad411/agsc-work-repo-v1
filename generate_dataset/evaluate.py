import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
from openai import OpenAI
from dotenv import load_dotenv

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
# Feature extraction
# -------------------------------
def extract_keywords(text):
    stopwords = set(["the","is","my","to","a","of","and","for","do","i","need","how","what","can"])
    return [w for w in text.lower().split() if w not in stopwords]


def extract_structured(text):
    words = text.lower().split()
    action_words = ["check","view","see","show","get","reset","change","cancel","book"]

    action = next((w for w in words if w in action_words), None)
    obj = " ".join([w for w in words if w != action])

    return f"action:{action} | object:{obj}"


# -------------------------------
# Fallback logic
# -------------------------------
def fallback_similarity(sim_full, sim_struct,
                        T_full=0.7,
                        T_struct=0.6,
                        T_full_soft=0.5):
    """
    Combined condition fallback:

    Step 1: Strong semantic match (high precision)
    Step 2: Structured recovery WITH embedding validation
    Step 3: Reject otherwise
    """

    # ✅ Step 1: Strong embedding match
    if sim_full >= T_full:
        return sim_full

    # 🔁 Step 2: Structured recovery (only if embedding is not too low)
    if sim_struct >= T_struct and sim_full >= T_full_soft:
        return sim_struct

    # ❌ Step 3: Reject
    return 0.0


# -------------------------------
# Process one category file
# -------------------------------
def process_file(file_path):

    df = pd.read_csv(file_path)
    results = []

    for _, row in df.iterrows():
        q1, q2 = row["query_a"], row["query_b"]

        emb1, emb2 = get_embedding(q1), get_embedding(q2)
        sim_full = cosine_sim(emb1, emb2)

        k1 = " ".join(extract_keywords(q1))
        k2 = " ".join(extract_keywords(q2))
        sim_keyword = cosine_sim(get_embedding(k1), get_embedding(k2))

        s1, s2 = extract_structured(q1), extract_structured(q2)
        sim_struct = cosine_sim(get_embedding(s1), get_embedding(s2))

        sim_fallback = improved_fallback(sim_full, sim_struct)#fallback_similarity(sim_full, sim_struct)

        results.append({
            "query_a": q1,
            "query_b": q2,
            "sim_full": sim_full,
            "sim_keyword": sim_keyword,
            "sim_struct": sim_struct,
            "sim_fallback": sim_fallback,
            "intent_equivalent": row["intent_equivalent"]
        })

    return pd.DataFrame(results)


# -------------------------------
# Metrics
# -------------------------------
def compute_metrics(df, threshold, category_type):

    if category_type in ["A", "B"]:
        # Should match → MISS
        return {
            "miss_full": (df["sim_full"] < threshold).mean(),
            "miss_keyword": (df["sim_keyword"] < threshold).mean(),
            "miss_struct": (df["sim_struct"] < threshold).mean(),
            "miss_fallback": (df["sim_fallback"] < threshold).mean()
        }
    else:
        # Should NOT match → false positive
        return {
            "fp_full": (df["sim_full"] >= threshold).mean(),
            "fp_keyword": (df["sim_keyword"] >= threshold).mean(),
            "fp_struct": (df["sim_struct"] >= threshold).mean(),
            "fp_fallback": (df["sim_fallback"] >= threshold).mean()
        }

def improved_fallback(sim_full, sim_struct,
                      T_full=0.7,
                      T_struct=0.6,
                      T_struct_high=0.75):

    # Strong semantic match
    if sim_full >= T_full:
        return sim_full

    # Structured recovery BUT with safety
    if sim_struct >= T_struct:
        # Only accept if structured is VERY strong
        if sim_struct >= T_struct_high:
            return sim_struct
        else:
            return 0.0

    return 0.0


# -------------------------------
# Main evaluation
# -------------------------------
def run_evaluation(dataset_name):

    dataset_path = os.path.join("datasets", dataset_name)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    results_dir = os.path.join("results", f"{dataset_name}_results_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    categories = ["A", "B", "C", "D"]
    thresholds = [0.7, 0.6, 0.5]

    summary_rows = []

    for cat in categories:

        file_path = os.path.join(dataset_path, f"cat_{cat}.csv")
        print(f"\nProcessing Category {cat}...")

        df_res = process_file(file_path)

        df_res.to_csv(os.path.join(results_dir, f"category_{cat}_results.csv"), index=False)

        for t in thresholds:
            metrics = compute_metrics(df_res, t, cat)

            row = {
                "category": cat,
                "threshold": t,
                **metrics,
                "avg_full": df_res["sim_full"].mean(),
                "avg_struct": df_res["sim_struct"].mean(),
                "avg_fallback": df_res["sim_fallback"].mean()
            }

            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print("\n=== SUMMARY ===")
    print(summary_df)

    # -------------------------------
    # Charts
    # -------------------------------

    # Miss / FP chart
    plt.figure()

    for method in ["full", "struct", "fallback"]:
        vals = summary_df.groupby("threshold")[f"miss_{method}"].mean() \
            if "miss_full" in summary_df else summary_df.groupby("threshold")[f"fp_{method}"].mean()

        plt.plot(vals.index, vals.values, label=method)

    plt.xlabel("Threshold")
    plt.ylabel("Error Rate")
    plt.title("Error Rate vs Threshold")
    plt.legend()
    plt.savefig(os.path.join(results_dir, "miss_rate_chart.png"))

    # Avg similarity chart
    plt.figure()
    summary_df.groupby("category")[["avg_full","avg_struct","avg_fallback"]].mean().plot(kind="bar")
    plt.title("Average Similarity Comparison")
    plt.savefig(os.path.join(results_dir, "avg_similarity_chart.png"))

    print(f"\nResults saved in: {results_dir}")


# -------------------------------
# Entry point
# -------------------------------
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python evaluate.py dataset_1")
        sys.exit(1)

    dataset_name = sys.argv[1]

    run_evaluation(dataset_name)