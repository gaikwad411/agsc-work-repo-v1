from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
import numpy as np

kw = KeyBERT(model='all-MiniLM-L6-v2')
st = SentenceTransformer('all-MiniLM-L6-v2')  # loads from cache, no download

def get_anchors(text):
    kws = kw.extract_keywords(text, keyphrase_ngram_range=(1,2), stop_words='english', top_n=3)
    return set(k.lower() for k, _ in kws)

def anchor_emb_sim(a, b):
    if not a or not b: return 0.0
    ea = st.encode(list(a), convert_to_numpy=True).mean(axis=0)
    eb = st.encode(list(b), convert_to_numpy=True).mean(axis=0)
    return float(max(0.0, np.dot(ea,eb)/(np.linalg.norm(ea)*np.linalg.norm(eb))))

pairs = [
    ('How to reset my password?', 'Can you guide me on how to update my login credentials?', 'Cat A'),
    ('How do I cancel my order?', 'How do I return my order?', 'Cat D'),
]
for qa, qb, cat in pairs:
    ka = get_anchors(qa)
    kb = get_anchors(qb)
    s = anchor_emb_sim(ka, kb)
    print(cat + ': AnchorEmbSim=' + str(round(s,3)))
    print('  A=' + str(ka))
    print('  B=' + str(kb))
