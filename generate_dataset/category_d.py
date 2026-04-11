def generate_adversarial_pairs(topic, n=5):
    prompt = f"""You are building a research dataset to test query intent detection in 
semantic caching systems.

Topic area: {topic}

Generate {n} pairs of queries where:
- Both queries are about the SAME general topic
- They share similar vocabulary and sentence structure  
- BUT they have DIFFERENT intents — the answer to one would be WRONG for the other
- The difference must hinge on exactly ONE or TWO key anchor words

The pairs must be designed so that an embedding model (like Sentence-BERT) would 
rate them as highly similar (cosine > 0.85), but a human would clearly see they 
need different answers.

Good examples of the pattern:
- "causes of X" vs "consequences of X"  
- "advantages of X" vs "disadvantages of X"
- "X in adults" vs "X in children"
- "before X" vs "after X"
- "how to start X" vs "how to stop X"

Return ONLY a JSON array of objects, no explanation:
[
  {
    "query_a": "...",
    "query_b": "...",
    "differing_anchors": ["word1", "word2"],
    "why_different": "one sentence explanation"
  }
]"""

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        response_format={"type": "json_object"}
    )
    return response