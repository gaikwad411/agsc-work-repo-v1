"""
wordnet_veto.py - WordNet verb-mismatch verifier (thesis Section 4.5.1)
=======================================================================

Targets the most common near-miss pattern in the synthetic data: the two
queries ask for a different ACTION ("cancel" vs "pause" my subscription).

Rule
  1. Main verbs. POS-tag each query (NLTK averaged perceptron tagger) and keep
     tokens tagged VB*, lemmatised to their verb base form with WordNet.
     Auxiliaries, modals and "wish" verbs carry no action and are dropped
     (be, do, have, can, will, want, need, ...). Imperatives at the start of a
     query ("Cancel my subscription") are often tagged as nouns, so the first
     content token also counts as a verb when WordNet lists a verb sense for it.
  2. Verb match. Verbs u and v match if u == v or they share at least one
     WordNet verb synset (synonyms: change ~ modify; not: cancel ~ pause).
  3. Score. s_WN = share of all main verbs (of both queries) that have a match
     in the other query. If either query has no main verb, there is nothing to
     compare and s_WN = 1 (no veto).
     s_WN = 0 means no verb of one query matches any verb of the other, which is
     the binary rule "veto if the verbs differ and share no synset".
     In the veto study the threshold t on s_WN is tuned by cross-validation like
     every other verifier (t = 1 vetoes on any unmatched verb).

Requires: pip install nltk ; nltk.download('wordnet'), ('omw-1.4'),
          ('averaged_perceptron_tagger_eng')
"""

import re
from functools import lru_cache

import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Verbs that carry no action of their own in a customer query.
NON_ACTION_VERBS = {
    "be", "do", "have", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "want", "need", "like", "wish", "try", "help",
    "let", "please", "know", "tell", "think", "seem",
}
# Politeness words that may precede an imperative ("Please cancel my order").
# Only a query that STARTS with the verb (after these) is treated as an
# imperative; after a question word ("What documents ...") the token is a noun.
_OPENERS = {"please", "hi", "hello", "hey", "kindly"}


@lru_cache(maxsize=None)
def main_verbs(text):
    tokens = _TOKEN.findall(text)
    if not tokens:
        return frozenset()
    tagged = nltk.pos_tag(tokens)
    verbs = set()
    first_content = next((i for i, t in enumerate(tokens) if t.lower() not in _OPENERS), None)
    for i, (tok, tag) in enumerate(tagged):
        low = tok.lower()
        is_verb = tag.startswith("VB")
        # Imperative fix: "Cancel my order", "Track my order" are tagged NN/NNP.
        if not is_verb and i == first_content and tag.startswith(("NN", "VB")) \
                and wn.synsets(low, pos=wn.VERB):
            is_verb = True
        if not is_verb:
            continue
        lemma = _lemmatizer.lemmatize(low, pos="v")
        if lemma in NON_ACTION_VERBS or not wn.synsets(lemma, pos=wn.VERB):
            continue
        verbs.add(lemma)
    return frozenset(verbs)


@lru_cache(maxsize=None)
def _verb_synsets(verb):
    return frozenset(wn.synsets(verb, pos=wn.VERB))


def verbs_match(u, v):
    return u == v or bool(_verb_synsets(u) & _verb_synsets(v))


def wordnet_score(a, b):
    """Share of main verbs with a WordNet-synonym counterpart in the other query."""
    va, vb = main_verbs(a), main_verbs(b)
    if not va or not vb:
        return 1.0
    matched = sum(any(verbs_match(u, v) for v in vb) for u in va) + \
              sum(any(verbs_match(v, u) for u in va) for v in vb)
    return matched / (len(va) + len(vb))


if __name__ == "__main__":
    examples = [
        ("Cancel my subscription", "Pause my subscription"),
        ("How do I change my address?", "How can I modify my address?"),
        ("How do I cancel my order?", "How do I return my order?"),
        ("When will I get my card?", "When will I receive my card?"),
        ("What is the status of project A?", "What is the status of project B?"),
    ]
    for a, b in examples:
        print(f"{wordnet_score(a, b):.2f}  {sorted(main_verbs(a))} vs {sorted(main_verbs(b))}  | {a} / {b}")
