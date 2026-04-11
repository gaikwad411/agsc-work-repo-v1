def generate_near_identical_pairs(seed_query, n=3):
    prompt = f"""Given this query: "{seed_query}"

Generate {n} very different rephrased versions that also mean different things 
and use almost the different words. 

Return ONLY a JSON array: ["version 1", "version 2", ...]"""
