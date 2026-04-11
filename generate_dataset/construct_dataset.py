import openai
import json
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

client = openai.OpenAI()
model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 1: Generate pairs using OpenAI
# (run your four generation functions above)

# Step 2: Compute and store embedding similarity for every pair
def compute_embedding_similarity(query_a, query_b):
    emb_a = model.encode([query_a])
    emb_b = model.encode([query_b])
    return float(cosine_similarity(emb_a, emb_b)[0][0])

# Step 3: Build the dataset record
def build_record(query_a, query_b, intent_label,
                 category, anchors_a=None, anchors_b=None):
    sim = compute_embedding_similarity(query_a, query_b)
    return {
        "query_a": query_a,
        "query_b": query_b,
        "intent_equivalent": intent_label,  # True or False
        "category": category,               # A, B, C, or D
        "cosine_similarity": round(sim, 4),
        "anchors_a": anchors_a or [],       # ground truth anchors
        "anchors_b": anchors_b or [],
        "source": "gpt-4o-mini-generated"
    }

# Step 4: Verify Cat D pairs actually have high cosine similarity
# Discard any Cat D pair with cosine < 0.75 — they are not truly adversarial
def verify_adversarial(record):
    return record["cosine_similarity"] >= 0.75

# Step 5: Save
records = []  # fill with all generated records
df = pd.DataFrame(records)
df.to_csv("agsc_eval_dataset_v1.csv", index=False)
df.to_json("agsc_eval_dataset_v1.json", orient="records", indent=2)