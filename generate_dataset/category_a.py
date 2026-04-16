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
You are creating adversarial paraphrases for semantic evaluation.

Original query:
"{seed_query}"

Generate {n} queries that:
- Have EXACT same intent
- DO NOT reuse key terms from original query
- Replace domain words with indirect descriptions

Examples:
"reset password" → "regain access to my account credentials"
"check balance" → "see how much money is available to me"

Rules:
- Avoid words: password, reset, change, account (if present)
- Use descriptive or indirect phrasing
- Make them semantically equivalent but lexically very different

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