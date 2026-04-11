import os
import json
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from openai import OpenAI

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Local embedding model
# -------------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -------------------------------
# Step 1: Generate pairs using OpenAI
# -------------------------------
def generate_query_pair(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You generate query pairs for semantic evaluation."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content


# -------------------------------
# Step 2: Compute embedding similarity
# -------------------------------
def compute_embedding_similarity(query_a, query_b):
    emb_a = model.encode([query_a])
    emb_b = model.encode([query_b])
    return float(cosine_similarity(emb_a, emb_b)[0][0])


# -------------------------------
# Step 3: Build dataset record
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
# Step 4: Verify adversarial pairs
# -------------------------------
def verify_adversarial(record):
    return record["cosine_similarity"] >= 0.75


# -------------------------------
# Step 5: Example usage
# -------------------------------
records = []

# Example generation loop
for _ in range(5):
    output = generate_query_pair("Generate two semantically similar user queries.")

    # Assume output format: "Query A: ... \n Query B: ..."
    try:
        lines = output.split("\n")
        query_a = lines[0].replace("Query A:", "").strip()
        query_b = lines[1].replace("Query B:", "").strip()

        record = build_record(
            query_a,
            query_b,
            intent_label=True,
            category="A"
        )

        records.append(record)

    except Exception as e:
        print("Skipping malformed output:", output)


# Filter adversarial if needed
records = [r for r in records if verify_adversarial(r)]

# Save dataset
df = pd.DataFrame(records)

df.to_csv("agsc_eval_dataset_v1.csv", index=False)
df.to_json("agsc_eval_dataset_v1.json", orient="records", indent=2)

print(f"Saved {len(records)} records.")