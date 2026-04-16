from openai import OpenAI
import json

client = OpenAI()

def generate_paraphrase_pairs(seed_query, n=5):
    prompt = f"""You are helping build an NLP research dataset.

Given this query: "{seed_query}"

Generate {n} paraphrases that:
- Ask for EXACTLY the same information
- Use different vocabulary, sentence structure, or formality
- Vary from casual to formal, from short to long
- Some should be quite different in wording from the original

Return ONLY a JSON object with key "paraphrases" containing an array of strings.
Example format:
{{"paraphrases": ["paraphrase 1", "paraphrase 2"]}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        response_format={"type": "json_object"}
    )

    content = response.choices[0].message.content

    try:
        data = json.loads(content)
        return data["paraphrases"]
    except Exception as e:
        print("Error parsing response:", content)
        return []

from openai import OpenAI
import json

client = OpenAI()

def generate_low_similarity_paraphrases(seed_query, n=5):
    prompt = f"""
You are creating a challenging NLP evaluation dataset.

Given this query:
"{seed_query}"

Generate {n} alternative queries that:

- Express EXACTLY the same intent
- Use VERY DIFFERENT wording (avoid same keywords)
- Use synonyms, indirect phrasing, or descriptive language
- Avoid reusing important words from the original query
- Prefer longer, more descriptive sentences when possible
- Make them semantically equivalent but lexically distant

Goal:
These should be HARD for embedding similarity to match.

Return JSON:
{{"paraphrases": ["...", "..."]}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,  # more diversity
        response_format={"type": "json_object"}
    )

    content = response.choices[0].message.content

    try:
        data = json.loads(content)
        return data["paraphrases"]
    except:
        print("Parsing failed:", content)
        return []