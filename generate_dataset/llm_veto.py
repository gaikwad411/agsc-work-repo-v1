"""
llm_veto.py - cosine gate + small-LLM judge veto (Category D focus)
===================================================================

Gate 1  cosine(q, cached) >= theta
Gate 2  a small LLM answers: "Would ONE correct answer fully serve both queries?"
        YES -> keep the cache hit, NO -> veto.

Backends
  openai : e.g. gpt-4o-mini, gpt-4.1-mini, gpt-4.1-nano (OPENAI_API_KEY in .env).
           Uses token log-probabilities, so the score is P(YES) in [0, 1].
  ollama : any local model, e.g. qwen2.5:3b, gemma2:2b, llama3.2:3b
           (ollama must be running: `ollama serve`). The score is binary 1 / 0.

Evaluation is identical to nli_veto.py (same thresholds, held-out 5x5 CV,
paired bootstrap), so results sit directly next to the NLI / QQP numbers.
nli_veto.py must be in the same folder.

Cost control
  --max-pairs N   keep every negative pair (incl. all Category D) and sample
                  same-intent pairs to reach N. Rates are reported as shares,
                  so sampling positives does not bias them.
  Judgments are cached in results/llm_cache_<model>.jsonl and reused on reruns.

Usage
  python llm_veto.py dataset_9 --scope all --backend openai --model gpt-4o-mini
  python llm_veto.py dataset_9 --scope all --backend ollama --model qwen2.5:3b --max-pairs 1000
  python llm_veto.py dataset_6 --backend ollama --model gemma2:2b       # not gpt-4o-mini: it made dataset_6's labels
"""

import argparse
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import nli_veto as nv  # load_pairs, cv_eval, rates, bootstrap_diff, THETAS, TAUS

SYSTEM = (
    "You decide whether a cached answer can be reused. You are given two customer queries. "
    "Answer YES if a single correct answer would fully satisfy BOTH queries: the same request, "
    "needing the same information or the same action. Different wording, extra details, typos, "
    "or a question versus a statement of the same problem do NOT matter. "
    "Answer NO if they ask for a different action, different information, or describe a "
    "different situation that would need a different answer. Reply with only YES or NO."
)


def user_msg(a, b):
    return f"Query 1: {a}\nQuery 2: {b}\nCan one answer serve both? YES or NO"


# ═══════════════════════════════════════════════════════════════════════════
# BACKENDS
# ═══════════════════════════════════════════════════════════════════════════

class OpenAIJudge:
    def __init__(self, model):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY not found. Run from the folder that contains .env")
        self.client, self.model = OpenAI(api_key=key), model

    def __call__(self, a, b):
        for attempt in range(5):
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=1,
                    logprobs=True, top_logprobs=10,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": user_msg(a, b)}])
                ms = (time.perf_counter() - t0) * 1000
                p_yes = p_no = 0.0
                for t in r.choices[0].logprobs.content[0].top_logprobs:
                    tok = t.token.strip().upper()
                    if tok.startswith("YES"):
                        p_yes += math.exp(t.logprob)
                    elif tok.startswith("NO"):
                        p_no += math.exp(t.logprob)
                if p_yes + p_no == 0:  # fall back to the generated token
                    text = (r.choices[0].message.content or "").strip().upper()
                    return (1.0 if text.startswith("YES") else 0.0), ms
                return p_yes / (p_yes + p_no), ms
            except Exception as e:
                time.sleep(2 ** attempt)
                last = e
        raise RuntimeError(f"OpenAI call failed: {last}")


class OllamaJudge:
    def __init__(self, model, url="http://localhost:11434/api/chat"):
        self.model, self.url = model, url
        try:
            urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        except Exception:
            raise SystemExit("Ollama is not reachable on localhost:11434. Start it with `ollama serve` "
                             f"and pull the model with `ollama pull {model}`.")

    def __call__(self, a, b):
        body = json.dumps({
            "model": self.model, "stream": False,
            "options": {"temperature": 0, "num_predict": 3},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user_msg(a, b)}],
        }).encode()
        t0 = time.perf_counter()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = json.loads(resp.read())["message"]["content"].strip().upper()
        ms = (time.perf_counter() - t0) * 1000
        return (1.0 if text.startswith("YES") else 0.0), ms


class FakeJudge:  # offline test only
    def __call__(self, a, b):
        return float(np.random.default_rng(abs(hash(a + b)) % 2**32).random()), 0.0


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--backend", choices=["openai", "ollama"], default="openai")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--scope", choices=["BD", "all"], default="BD")
    p.add_argument("--floor", type=float, default=0.5)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--workers", type=int, default=None, help="parallel calls (default 8 openai, 1 ollama)")
    p.add_argument("--targets", nargs="+", type=float, default=[0.9, 0.8, 0.7])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    df = nv.load_pairs(args.dataset)
    if args.scope == "BD":
        df = df[df["category"].isin(["B", "D"])]
    df = df[df["cos"] >= args.floor].reset_index(drop=True)  # below the floor Gate 1 rejects anyway
    if args.max_pairs and len(df) > args.max_pairs:
        neg, pos = df[df["y"] == 0], df[df["y"] == 1]
        n_pos = max(args.max_pairs - len(neg), 0)
        df = pd.concat([neg, pos.sample(n=min(n_pos, len(pos)), random_state=args.seed)],
                       ignore_index=True)
    y, cos = df["y"].to_numpy(), df["cos"].to_numpy()
    is_d = (df["category"] == "D").to_numpy()
    print(f"{args.dataset} scope={args.scope}: judging {len(df)} pairs "
          f"({(y == 1).sum()} same-intent, {(y == 0).sum()} different, {is_d.sum()} Category D) "
          f"with {args.backend}:{args.model}")

    judge = FakeJudge() if args.fake else (
        OpenAIJudge(args.model) if args.backend == "openai" else OllamaJudge(args.model))

    os.makedirs("results", exist_ok=True)
    cache_path = os.path.join("results", f"llm_cache_{args.backend}_{args.model.replace(':', '_').replace('/', '_')}.jsonl")
    cache = {}
    if os.path.exists(cache_path) and not args.fake:
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cache[(r["a"], r["b"])] = (r["score"], r["ms"])
    todo = [(a, b) for a, b in zip(df["query_a"].astype(str), df["query_b"].astype(str)) if (a, b) not in cache]
    print(f"  cached judgments: {len(df) - len(todo)}, new calls: {len(todo)}")

    workers = args.workers or (8 if args.backend == "openai" else 1)
    done, t_start = 0, time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex, \
            open(cache_path, "a", encoding="utf-8") as fh:
        for (a, b), (score, ms) in zip(todo, ex.map(lambda ab: judge(*ab), todo)):
            cache[(a, b)] = (score, ms)
            if not args.fake:
                fh.write(json.dumps({"a": a, "b": b, "score": score, "ms": ms}) + "\n")
            done += 1
            if done % 100 == 0 or done == len(todo):
                rate = done / (time.perf_counter() - t_start)
                print(f"  judged {done}/{len(todo)}  ({rate:.1f}/s)", flush=True)

    sc = np.array([cache[(a, b)][0] for a, b in zip(df["query_a"].astype(str), df["query_b"].astype(str))])
    lat = np.array([cache[(a, b)][1] for a, b in zip(df["query_a"].astype(str), df["query_b"].astype(str))])
    df["score_llm"] = sc

    # how the judge sees each group
    same = sc >= 0.5
    print(f"\nJudge says SAME request: same-intent pairs {same[y == 1].mean():.1%} | "
          f"Category D {same[is_d].mean():.1%} | other different-intent {same[(y == 0) & ~is_d].mean() if ((y == 0) & ~is_d).any() else float('nan'):.1%}")
    print(f"Latency per call: mean {lat.mean():.0f} ms, p95 {np.percentile(lat, 95):.0f} ms "
          f"({'API round-trip' if args.backend == 'openai' else 'local'})")

    print(f"\n{'target kept':>11s} | {'cosine alone':>24s} | {'cosine + LLM veto':>24s} | D diff 95% CI")
    rows = []
    for frac in args.targets:
        pb, pv = nv.cv_eval(cos, sc, y, frac)
        kb, db, _ = nv.rates(pb, y, is_d)
        kv, dv, _ = nv.rates(pv, y, is_d)
        lo, hi = nv.bootstrap_diff(pb, pv, is_d) if is_d.any() else (np.nan, np.nan)
        sig = "significant" if hi < 0 or lo > 0 else "n.s."
        print(f"{frac:>10.0%} | kept {kb:6.1%}  D served {db:6.1%} | kept {kv:6.1%}  D served {dv:6.1%} | "
              f"[{lo:+.3f}, {hi:+.3f}] {sig}")
        rows.append({"target": frac, "cos_kept": kb, "cos_catD_served": db,
                     "veto_kept": kv, "veto_catD_served": dv, "ci_lo": lo, "ci_hi": hi})

    def auc(v, yy):
        r = pd.Series(v).rank().to_numpy()
        n1, n0 = yy.sum(), len(yy) - yy.sum()
        return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    print(f"\nAUC same vs different: cosine {auc(cos, y):.3f} | LLM {auc(sc, y):.3f}")

    tag = f"{args.backend}_{args.model.replace(':', '_').replace('/', '_')}"
    out = os.path.join("results", f"{args.dataset}_llm_{tag}_{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "judgments.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "frontier.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"dataset": args.dataset, "backend": args.backend, "model": args.model,
                   "scope": args.scope, "n_pairs": int(len(df)), "n_catD": int(is_d.sum()),
                   "judge_same_rate": {"same_intent": float(same[y == 1].mean()),
                                       "catD": float(same[is_d].mean()) if is_d.any() else None},
                   "auc": {"cosine": auc(cos, y), "llm": auc(sc, y)},
                   "latency_ms": {"mean": float(lat.mean()), "p95": float(np.percentile(lat, 95))},
                   "frontier": rows}, fh, indent=2, default=float)
    if args.fake:
        print("\n*** FAKE JUDGE - test run only ***")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()