def generate_near_identical_pairs(seed_query, n=3):
    prompt = f"""Given this query: "{seed_query}"

Generate {n} very slightly rephrased versions that mean exactly the same thing 
and use almost the same words. Only change: word order, add/remove articles, 
minor synonym substitution.

Return ONLY a JSON array: ["version 1", "version 2", ...]"""