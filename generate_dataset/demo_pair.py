"""
demo_pair.py - run every cache decision method on ONE query pair
================================================================

Shows, step by step, how each method decides whether the cached query's answer
can be reused for the new query:

  gptcache      cosine >= theta                                  (baseline)
  agsc-yake     alpha * Jaccard(YAKE anchors) + (1-alpha) * cos >= tau_h
  agsc-keybert  alpha * cos(KeyBERT anchor embeddings) + (1-alpha) * cos >= tau_h
  nli           cosine >= gate  AND  mutual entailment >= tau_nli  (two-stage)
  qqp           cosine >= gate  AND  P(duplicate)      >= tau_qqp  (two-stage)
  llm           cosine >= gate  AND  LLM says "one answer serves both" (two-stage)

Thresholds here are fixed defaults for illustration. In the experiments they
were tuned by cross-validation, so treat this as a walkthrough, not a benchmark.

Each method loads only its own libraries; if one is missing it is skipped with
a message and the rest still run.

Examples
  python demo_pair.py "How do I cancel my order?" "How do I return my order?"
  python demo_pair.py "When will I get my card?" "When will I receive my card?" --llm-model qwen2.5:3b
  python demo_pair.py "reset my password" "change my password" --methods gptcache agsc-yake nli
  python demo_pair.py "q1" "q2" --cosine 0.78      # supply cosine yourself (no embedding call)
  python demo_pair.py "q1" "q2" --embed minilm     # local embeddings (different scale than OpenAI!)
"""

import argparse
import math
import os
import time

import numpy as np

ALL = ["gptcache", "agsc-yake", "agsc-keybert", "nli", "qqp", "llm"]
LLM_SYSTEM = (
    "You decide whether a cached answer can be reused. You are given two customer queries. "
    "Answer YES if a single correct answer would fully satisfy BOTH queries: the same request, "
    "needing the same information or the same action. Different wording, extra details, typos, "
    "or a question versus a statement of the same problem do NOT matter. "
    "Answer NO if they ask for a different action, different information, or describe a "
    "different situation that would need a different answer. Reply with only YES or NO."
)

_st = None


def st_model():
    global _st
    if _st is None:
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _st


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, (time.perf_counter() - t0) * 1000


def verdict(hit):
    return "HIT  (serve cached answer)" if hit else "MISS (call the LLM)"


# ═══════════════════════════════════════════════════════════════════════════
# COSINE
# ═══════════════════════════════════════════════════════════════════════════

def cosine_openai(a, b):
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    r = client.embeddings.create(model="text-embedding-3-small", input=[a, b])
    return cos(r.data[0].embedding, r.data[1].embedding)


def cosine_minilm(a, b):
    e = st_model().encode([a, b])
    return cos(e[0], e[1])


# ═══════════════════════════════════════════════════════════════════════════
# ANCHORS (same settings as evaluate_agsc_v5.py)
# ═══════════════════════════════════════════════════════════════════════════

def yake_anchors(text):
    import yake
    kw = yake.KeywordExtractor(top=5, stopwords=None)
    return {k.lower() for k, _ in kw.extract_keywords(text)[:3]}


def keybert_anchors(text):
    from keybert import KeyBERT
    kb = KeyBERT(model=st_model())
    return {k.lower() for k, _ in kb.extract_keywords(
        text, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=3)}


def jaccard(x, y):
    return len(x & y) / len(x | y) if (x or y) else 0.0


def anchor_emb_sim(x, y):
    if not x or not y:
        return jaccard(x, y)
    m = st_model()
    ex = m.encode(sorted(x)).mean(axis=0)
    ey = m.encode(sorted(y)).mean(axis=0)
    return max(0.0, cos(ex, ey))


# ═══════════════════════════════════════════════════════════════════════════
# CROSS-ENCODERS
# ═══════════════════════════════════════════════════════════════════════════

def nli_scores(a, b):
    from sentence_transformers import CrossEncoder
    m = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")
    cfg = getattr(m, "config", None) or m.model.config
    labels = {i: str(l).lower() for i, l in cfg.id2label.items()}
    logits = np.asarray(m.predict([(a, b), (b, a)]), float)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    named = [{labels[i]: float(p[i]) for i in range(len(p))} for p in probs]
    return named  # [a->b, b->a], each {contradiction, entailment, neutral}


def qqp_score(a, b):
    from sentence_transformers import CrossEncoder
    m = CrossEncoder("cross-encoder/quora-distilroberta-base", device="cpu")
    s = float(np.asarray(m.predict([(a, b)]), float).ravel()[0])
    return s if 0 <= s <= 1 else 1 / (1 + math.exp(-s))


# ═══════════════════════════════════════════════════════════════════════════
# LLM JUDGE
# ═══════════════════════════════════════════════════════════════════════════

def llm_judge(a, b, backend, model):
    user = f"Query 1: {a}\nQuery 2: {b}\nCan one answer serve both? YES or NO"
    if backend == "openai":
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=10,
            messages=[{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": user}])
        py = pn = 0.0
        for t in r.choices[0].logprobs.content[0].top_logprobs:
            tok = t.token.strip().upper()
            py += math.exp(t.logprob) if tok.startswith("YES") else 0
            pn += math.exp(t.logprob) if tok.startswith("NO") else 0
        raw = (r.choices[0].message.content or "").strip()
        return (py / (py + pn) if py + pn else float(raw.upper().startswith("YES"))), raw
    import json
    import urllib.request
    body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0, "num_predict": 3},
                       "messages": [{"role": "system", "content": LLM_SYSTEM},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = json.loads(resp.read())["message"]["content"].strip()
    return float(raw.upper().startswith("YES")), raw


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Run all cache decision methods on one query pair")
    p.add_argument("query_new", help="incoming query")
    p.add_argument("query_cached", help="cached query whose answer might be reused")
    p.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--embed", choices=["openai", "minilm"], default="openai",
                   help="embedding for cosine (openai = text-embedding-3-small, as in the experiments)")
    p.add_argument("--cosine", type=float, default=None, help="supply cosine directly, skip embedding")
    p.add_argument("--theta", type=float, default=0.7, help="GPTCache threshold")
    p.add_argument("--alpha", type=float, default=0.5, help="AGSC anchor weight")
    p.add_argument("--tau-h", type=float, default=0.5, help="AGSC hit threshold")
    p.add_argument("--gate", type=float, default=0.7, help="cosine Gate 1 for the two-stage methods")
    p.add_argument("--tau-nli", type=float, default=0.5)
    p.add_argument("--tau-qqp", type=float, default=0.5)
    p.add_argument("--tau-llm", type=float, default=0.5)
    p.add_argument("--llm-backend", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--llm-model", default="qwen2.5:3b")
    args = p.parse_args()
    a, b = args.query_new, args.query_cached

    print(f'\nNew query    : "{a}"\nCached query : "{b}"\n')
    results = []

    # ── cosine (shared by every method) ───────────────────────────────────
    if args.cosine is not None:
        c, ms, src = args.cosine, 0.0, "given on command line"
    else:
        try:
            fn = cosine_openai if args.embed == "openai" else cosine_minilm
            c, ms = timed(fn, a, b)
            src = "text-embedding-3-small" if args.embed == "openai" else "all-MiniLM-L6-v2 (different scale)"
        except Exception as e:
            raise SystemExit(f"Cosine failed ({type(e).__name__}: {e}). "
                             f"Use --cosine 0.78 or --embed minilm to continue.")
    print(f"[cosine] {c:.4f}  ({src}, {ms:.0f} ms)")

    def section(name, fn):
        if name not in args.methods:
            return
        try:
            fn()
        except Exception as e:
            print(f"\n[{name}] SKIPPED: {type(e).__name__}: {e}")
            results.append((name, None, "skipped", 0.0))

    def run_gptcache():
        hit = c >= args.theta
        print(f"\n[gptcache] cosine {c:.4f} >= theta {args.theta}?  -> {verdict(hit)}")
        results.append(("GPTCache", hit, f"cos {c:.3f} vs {args.theta}", 0.0))

    def run_agsc(kind):
        def _():
            ext = yake_anchors if kind == "yake" else keybert_anchors
            (aa, t1) = timed(ext, a)
            (ab, t2) = timed(ext, b)
            (s, t3) = timed(jaccard if kind == "yake" else anchor_emb_sim, aa, ab)
            score = args.alpha * s + (1 - args.alpha) * c
            hit = score >= args.tau_h
            how = "Jaccard overlap" if kind == "yake" else "anchor-embedding cosine"
            print(f"\n[agsc-{kind}] anchors new    : {sorted(aa)}")
            print(f"[agsc-{kind}] anchors cached : {sorted(ab)}")
            print(f"[agsc-{kind}] {how}: {s:.3f}")
            print(f"[agsc-{kind}] score = {args.alpha}*{s:.3f} + {1 - args.alpha:.1f}*{c:.3f} = {score:.3f} "
                  f">= {args.tau_h}?  -> {verdict(hit)}   ({t1 + t2 + t3:.0f} ms)")
            results.append((f"AGSC-{kind.upper() if kind == 'yake' else 'KeyBERT'}", hit,
                            f"score {score:.3f} vs {args.tau_h}", t1 + t2 + t3))
        return _

    def gate_note(name):
        print(f"\n[{name}] Gate 1: cosine {c:.4f} >= {args.gate}? "
              f"{'pass -> run Gate 2' if c >= args.gate else 'FAIL -> MISS without Gate 2'}")
        return c >= args.gate

    def run_nli():
        passed = gate_note("nli")
        (named, ms) = timed(nli_scores, a, b)
        fwd, bwd = named
        mutual = min(fwd.get("entailment", 0), bwd.get("entailment", 0))
        hit = passed and mutual >= args.tau_nli
        print(f"[nli] new -> cached : entail {fwd.get('entailment', 0):.3f}  contra {fwd.get('contradiction', 0):.3f}  neutral {fwd.get('neutral', 0):.3f}")
        print(f"[nli] cached -> new : entail {bwd.get('entailment', 0):.3f}  contra {bwd.get('contradiction', 0):.3f}  neutral {bwd.get('neutral', 0):.3f}")
        print(f"[nli] mutual entailment {mutual:.3f} >= {args.tau_nli}?  -> {verdict(hit)}   ({ms:.0f} ms incl. model load)")
        results.append(("Cosine + NLI", hit, f"mutual entail {mutual:.3f}", ms))

    def run_qqp():
        passed = gate_note("qqp")
        (s, ms) = timed(qqp_score, a, b)
        hit = passed and s >= args.tau_qqp
        print(f"[qqp] P(duplicate) {s:.3f} >= {args.tau_qqp}?  -> {verdict(hit)}   ({ms:.0f} ms incl. model load)")
        results.append(("Cosine + QQP", hit, f"P(dup) {s:.3f}", ms))

    def run_llm():
        passed = gate_note("llm")
        ((s, raw), ms) = timed(llm_judge, a, b, args.llm_backend, args.llm_model)
        hit = passed and s >= args.tau_llm
        print(f"[llm] {args.llm_backend}:{args.llm_model} said '{raw}'  (score {s:.3f}) -> {verdict(hit)}   ({ms:.0f} ms)")
        results.append((f"Cosine + LLM ({args.llm_model})", hit, f"score {s:.3f}", ms))

    section("gptcache", run_gptcache)
    section("agsc-yake", run_agsc("yake"))
    section("agsc-keybert", run_agsc("keybert"))
    section("nli", run_nli)
    section("qqp", run_qqp)
    section("llm", run_llm)

    print("\n" + "=" * 78)
    print(f"{'Method':32s} {'Decision':10s} {'Why':22s} {'Extra ms':>9s}")
    print("-" * 78)
    for name, hit, why, ms in results:
        d = "skipped" if hit is None else ("HIT" if hit else "MISS")
        print(f"{name:32s} {d:10s} {why:22s} {ms:9.0f}")
    print("=" * 78)
    print("Thresholds are fixed demo defaults; experiment results used CV-tuned thresholds.")
    print("Cross-encoder times include model loading on first use, so they overstate per-lookup cost.")


if __name__ == "__main__":
    main()