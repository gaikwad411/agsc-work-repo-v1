"""
AGSC — Audit the Cat D pairs that NLI KEEPS (is 0.688 a floor or a ceiling?)
============================================================================
nli_separability.py measured NLI min-entailment AUC(A vs D) = 0.685 raw /
0.688 declarative, and found ~48 Cat D pairs scoring >0.9 entailment. Reading
those pairs shows two very different populations mixed together:

  "How do I return a damaged product?" / "How do I exchange a damaged product?"
      -> a TRUE intent flip. NLI is wrong. This is the LRD target.

  "How do I book a lab test at home?" / "How do I schedule a lab test at home?"
      -> a SYNONYM pair. One cached answer serves both. NLI is RIGHT and the
         dataset label is wrong. This MISLABEL deflates the measured AUC.

This script asks an LLM judge to split the survivors into those two buckets,
then recomputes A-vs-D separability with the mislabels moved into Cat A, to
show which direction 0.688 moves.

THE CRITERION IS ANSWER-EQUIVALENCE, NOT SIMILARITY
  The judge is asked only: if query A's answer were already cached, would
  serving that same cached answer to query B be correct and complete? That is
  the question a cache actually faces. "Do these sound similar?" is the wrong
  question and is what got cosine into trouble in the first place.

CIRCULARITY WARNING — READ THIS
  Using an LLM to relabel data that then feeds an evaluation is circular
  unless a human checks the relabeling. That is why the judgments CSV carries
  an empty `human_verdict` column and why three scenarios are reported:
    (i)   ORIGINAL labels        - sanity check, should reproduce ~0.688
    (ii)  LLM-CORRECTED          - SUGGESTIVE ONLY, do not cite
    (iii) HUMAN-CORRECTED        - the number to cite, once human_verdict is filled
  The paper claim rests on (iii). (ii) exists to tell you whether (iii) is
  worth the human hours.

Usage:
  python generate_dataset/audit_catd_survivors.py
  python generate_dataset/audit_catd_survivors.py --keep-threshold 0.95
  python generate_dataset/audit_catd_survivors.py --judge-model gemma2:2b
  python generate_dataset/audit_catd_survivors.py --recompute

Outputs (generate_dataset/results/):
  catd_audit_judgments.csv   one row per judged pair + empty human_verdict column
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Reuse the separability maths so this script and nli_separability.py cannot
# disagree about what an AUC or a best-threshold point means.
try:
    from nli_separability import (analyse_signal, interpret_auc, POS_CAT, NEG_CAT,
                                  N_BINS, RESULTS_DIR)
except ImportError as e:
    sys.exit(f"ERROR: cannot import from nli_separability.py in {HERE}: {e}\n"
             f"       audit_catd_survivors.py must live next to it.")

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("ERROR: tqdm is required. pip install tqdm")

# ── Ollama config (matches evaluate_llm.py) ──────────────────────────────────
OLLAMA_TAGS   = "http://localhost:11434/api/tags"
OLLAMA_CHAT   = "http://localhost:11434/api/chat"
CONNECT_TIMEOUT = 5
REQUEST_TIMEOUT = 120

# Strongest first. The judge call is a subtle semantic distinction, so model
# strength matters more here than in evaluate_llm.py's yes/no task.
JUDGE_PREFERENCE = [
    "qwen2.5:7b", "llama3.1:8b", "llama3:8b", "mistral:7b", "qwen2.5:3b",
    "phi3.5:mini", "llama3.2:3b", "gemma2:9b", "gemma2:2b",
]
# Known degenerate on this machine — never auto-selected (see evaluate_llm.py
# notes; it collapses to a constant answer).
DEGENERATE_JUDGES = {"llama3.2:1b"}
FALLBACK_JUDGE = "gemma2:2b"

SEED = 42
DEFAULT_KEEP_THRESHOLD = 0.5      # the agsc_cli_v2.py stage-2 default
HIGH_CONF_ENTAIL = 0.95           # "NLI strongly says same-intent"

SAME, DIFF, PARSE_ERROR = "same_answer", "different_answer", "parse_error"


# ═══════════════════════════════════════════════════════════════════════════
# JUDGE PROMPT
# ═══════════════════════════════════════════════════════════════════════════

JUDGE_PROMPT = """You are auditing a semantic cache for a customer-support system.

A cache stores the answer to one question and reuses it for later questions.

QUESTION A: {qa}
QUESTION B: {qb}

Decide ONE thing only: if the system had already answered QUESTION A and saved \
that answer, would serving that SAME saved answer to QUESTION B be correct and \
complete?

Judge only whether one response serves both questions. Do NOT judge whether the \
questions sound similar or share words. Two questions can sound almost identical \
and still need different answers; they can also use completely different words \
and need the same answer.

- If one saved answer correctly and completely serves both: "same_answer"
- If QUESTION B needs information that the answer to QUESTION A would not \
provide: "different_answer"

Reply with ONLY this JSON object and nothing else:
{{"verdict": "same_answer" or "different_answer", "confidence": <number between 0 and 1>, "reason": "<one short clause naming the concrete difference in the required answer, or why one answer serves both>"}}"""


# ═══════════════════════════════════════════════════════════════════════════
# OLLAMA
# ═══════════════════════════════════════════════════════════════════════════

def check_ollama():
    try:
        r = requests.get(OLLAMA_TAGS, timeout=CONNECT_TIMEOUT)
        r.raise_for_status()
        return True, [m["name"] for m in r.json().get("models", [])]
    except requests.exceptions.ConnectionError:
        return False, []
    except Exception:
        return False, []


def pick_judge(requested, available):
    """
    Choose the strongest available judge. Never auto-selects a known-degenerate
    model; an explicit --judge-model is honoured but warned about.
    """
    if requested:
        if requested not in available:
            sys.exit(f"ERROR: judge model {requested!r} is not installed.\n"
                     f"       available: {available}\n"
                     f"       pull it with: ollama pull {requested}")
        if requested in DEGENERATE_JUDGES:
            print(f"  ** WARNING: {requested} is known to be degenerate on this "
                  f"machine (collapses to a constant answer). Its verdicts should "
                  f"not be trusted; check the control agreement rate below.")
        return requested

    for m in JUDGE_PREFERENCE:
        if m in available:
            return m

    usable = [m for m in available if m not in DEGENERATE_JUDGES]
    if usable:
        return usable[0]
    sys.exit(f"ERROR: no usable judge model installed (available: {available}; "
             f"excluded as degenerate: {sorted(DEGENERATE_JUDGES)}).\n"
             f"       pull one with: ollama pull {FALLBACK_JUDGE}")


def normalise_verdict(v):
    """
    Canonicalise a verdict string so hand-typed values work: case-insensitive,
    and spaces/hyphens count as underscores ("Same Answer", "different-answer").
    Unrecognised non-empty values are returned as-is so the caller can REFUSE
    them rather than silently mis-bucket a human's label.
    """
    s = str(v).strip().lower()
    if not s or s == "nan":
        return ""
    s = s.replace("-", "_").replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _parse_judgment(raw):
    """
    Extract the JSON object. Returns (verdict, confidence, reason) or None if
    unparseable. Tolerates a model that wraps JSON in prose or code fences,
    but never guesses a verdict from free text.
    """
    if not raw:
        return None
    s = raw.strip()
    if "```" in s:
        parts = [p for p in s.split("```") if "{" in p]
        if parts:
            s = parts[0]
            if s.lstrip().lower().startswith("json"):
                s = s.lstrip()[4:]
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    v = str(obj.get("verdict", "")).strip().lower().replace("-", "_").replace(" ", "_")
    if v not in (SAME, DIFF):
        return None
    try:
        conf = float(obj.get("confidence", float("nan")))
    except (TypeError, ValueError):
        conf = float("nan")
    if not np.isfinite(conf):
        conf = float("nan")
    else:
        conf = min(max(conf, 0.0), 1.0)
    reason = str(obj.get("reason", "")).strip().replace("\n", " ")[:300]
    return v, conf, reason


def judge_pair(model, qa, qb):
    """
    One judgment. temperature=0 and a fixed seed for reproducibility; retried
    once on unparseable output, then recorded as parse_error rather than
    guessed at.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(qa=qa, qb=qb)}],
        "stream": False,
        "format": "json",          # Ollama-side JSON constraint
        "options": {
            "temperature": 0.0,
            "seed": SEED,
            "top_p": 1.0,
            "num_predict": 200,
        },
    }

    last_raw = ""
    for attempt in (1, 2):
        try:
            r = requests.post(OLLAMA_CHAT, json=payload, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            last_raw = r.json().get("message", {}).get("content", "")
        except Exception as e:
            last_raw = f"<request failed: {e}>"
            time.sleep(1.0)
            continue
        parsed = _parse_judgment(last_raw)
        if parsed:
            return {"judge_verdict": parsed[0], "judge_confidence": parsed[1],
                    "judge_reason": parsed[2]}
    return {"judge_verdict": PARSE_ERROR, "judge_confidence": float("nan"),
            "judge_reason": f"unparseable after 2 attempts: {last_raw[:160]}"}


# ═══════════════════════════════════════════════════════════════════════════
# INPUT
# ═══════════════════════════════════════════════════════════════════════════

REQUIRED = ["pair_id", "category", "query_a", "query_b", "cosine", "min_entail"]


def load_scores(path):
    default_raw = os.path.join(RESULTS_DIR, "nli_separability_scores.csv")
    default_dec = os.path.join(RESULTS_DIR, "nli_separability_scores_declarative.csv")

    if path is None:
        path = default_raw if os.path.isfile(default_raw) else default_dec

    if not os.path.isfile(path):
        sys.exit(f"ERROR: scores CSV not found: {path}\n"
                 f"       looked for {default_raw}\n"
                 f"              and {default_dec}\n"
                 f"       run first: python generate_dataset/nli_separability.py")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} is missing column(s) {missing}.\n"
                 f"       columns present: {list(df.columns)}\n"
                 f"       If query_a/query_b are absent this CSV predates the query-text\n"
                 f"       columns - regenerate it:\n"
                 f"         python generate_dataset/nli_separability.py --recompute")

    # The judge must see the ORIGINAL user queries. query_a_scored /
    # query_b_scored are declarative-rewrite artifacts of NLI scoring and must
    # never be what we judge true intent on.
    if "query_a_scored" in df.columns:
        print("  note: this scores file has declarative-rewritten columns; the judge "
              "will see the ORIGINAL query_a/query_b, not the rewrites.")

    print(f"  scores : {os.path.relpath(path, HERE)}  ({len(df)} rows)")
    return df, path


def build_sets(df, keep_threshold, control_n, rng):
    """
    survivor  : Cat D that NLI KEEPS  (min_entail >= keep_threshold) - the audit set
    control_D : Cat D that NLI REJECTS (min_entail <  keep_threshold) - trusted DIFF
    control_A : random Cat A                                          - trusted SAME
    """
    d = df[df["category"] == NEG_CAT]
    a = df[df["category"] == POS_CAT]

    survivors = d[d["min_entail"] >= keep_threshold].copy()
    survivors["set"] = "survivor"

    rejected = d[d["min_entail"] < keep_threshold]
    n_cd = min(control_n, len(rejected))
    control_d = rejected.sample(n=n_cd, random_state=rng).copy() if n_cd else rejected.copy()
    control_d["set"] = "control_D"

    n_ca = min(control_n, len(a))
    control_a = a.sample(n=n_ca, random_state=rng).copy() if n_ca else a.copy()
    control_a["set"] = "control_A"

    print(f"  keep-threshold : {keep_threshold:g}  (min_entail >= this = NLI KEEPS)")
    print(f"  Cat D total    : {len(d)}")
    print(f"  survivors      : {len(survivors)}  ({len(survivors)/max(len(d),1)*100:.1f}% of Cat D "
          f"- NLI serves these from cache)")
    print(f"    of which min_entail >= {HIGH_CONF_ENTAIL:g}: "
          f"{int((survivors['min_entail'] >= HIGH_CONF_ENTAIL).sum())} "
          f"(NLI strongly says same-intent)")
    print(f"  control_D      : {len(control_d)}  (Cat D NLI rejected - judge should say "
          f"'{DIFF}')")
    print(f"  control_A      : {len(control_a)}  (Cat A - judge should say '{SAME}')")

    cols = REQUIRED + ["set"]
    return pd.concat([survivors[cols], control_d[cols], control_a[cols]],
                     ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# JUDGING (with cache + human_verdict preservation)
# ═══════════════════════════════════════════════════════════════════════════

JUDGE_COLS = ["judge_verdict", "judge_confidence", "judge_reason"]
OUT_COLS = (REQUIRED + ["set"] + JUDGE_COLS + ["judge_model", "human_verdict"])


def run_judgments(todo, model, out_path, recompute):
    """
    Judge every row in `todo`, reusing cached judgments keyed by
    (pair_id, set). Any human_verdict already written by hand is ALWAYS
    preserved, including across --recompute — losing manual sign-off to a
    rerun would be unrecoverable.
    """
    prior = pd.DataFrame()
    if os.path.isfile(out_path):
        prior = pd.read_csv(out_path)

    human = {}
    if not prior.empty and "human_verdict" in prior.columns:
        for _, r in prior.iterrows():
            v = r.get("human_verdict")
            if isinstance(v, str) and v.strip():
                human[(r["pair_id"], r["set"])] = v.strip()
        if human:
            print(f"  preserving {len(human)} existing human_verdict entries")

    cached = {}
    if not recompute and not prior.empty and "judge_verdict" in prior.columns:
        for _, r in prior.iterrows():
            if isinstance(r.get("judge_verdict"), str) and r["judge_verdict"] != PARSE_ERROR:
                cached[(r["pair_id"], r["set"])] = {
                    "judge_verdict": r["judge_verdict"],
                    "judge_confidence": r.get("judge_confidence", float("nan")),
                    "judge_reason": r.get("judge_reason", ""),
                    "judge_model": r.get("judge_model", ""),
                }

    need = [i for i, r in todo.iterrows() if (r["pair_id"], r["set"]) not in cached]
    if cached:
        print(f"  cached judgments reused : {len(todo) - len(need)}  "
              f"(pass --recompute to rejudge)")
    print(f"  judgments to run        : {len(need)}")

    rows = []
    with tqdm(total=len(need), desc=f"judging ({model})", unit="pair") as bar:
        for i, r in todo.iterrows():
            key = (r["pair_id"], r["set"])
            if key in cached:
                j = dict(cached[key])
            else:
                j = judge_pair(model, r["query_a"], r["query_b"])
                j["judge_model"] = model
                bar.update(1)
            out = {c: r[c] for c in REQUIRED + ["set"]}
            out.update(j)
            out["human_verdict"] = human.get(key, "")
            rows.append(out)

    return pd.DataFrame(rows)[OUT_COLS]


# ═══════════════════════════════════════════════════════════════════════════
# CONTROL: IS THE JUDGE TRUSTWORTHY?
# ═══════════════════════════════════════════════════════════════════════════

def control_report(j):
    """
    Agreement against the labels we trust:
      control_D (Cat D that NLI also rejected) should be different_answer
      control_A (Cat A)                        should be same_answer
    A judge that fails these has no authority over the survivors.
    """
    L = []
    w = L.append
    w("-" * 78)
    w("  JUDGE RELIABILITY (control sets — labels we trust)")
    w("-" * 78)

    stats = {}
    for setname, expected in (("control_D", DIFF), ("control_A", SAME)):
        sub = j[j["set"] == setname]
        if sub.empty:
            w(f"    {setname:<10} empty - cannot assess")
            stats[setname] = None
            continue
        parsed = sub[sub["judge_verdict"] != PARSE_ERROR]
        agree = int((parsed["judge_verdict"] == expected).sum())
        n = len(parsed)
        rate = agree / n if n else float("nan")
        stats[setname] = rate
        w(f"    {setname:<10} expected '{expected}'  ->  agreement {agree}/{n} "
          f"= {rate:.1%}   (parse errors: {len(sub) - n})")

    rates = [v for v in stats.values() if v is not None and np.isfinite(v)]
    overall = float(np.mean(rates)) if rates else float("nan")
    w("")
    w(f"    mean control agreement : {overall:.1%}")

    if not np.isfinite(overall):
        verdict = "UNKNOWN - controls produced no parseable judgments."
    elif overall >= 0.85:
        verdict = "judge looks RELIABLE on cases we can check."
    elif overall >= 0.70:
        verdict = ("judge is MARGINAL - treat survivor verdicts as a triage aid only, "
                   "not as labels.")
    else:
        verdict = ("judge is UNRELIABLE on cases we can check - its survivor verdicts "
                   "carry little weight. Do NOT cite scenario (ii); a stronger judge "
                   "or human labelling is required.")
    w(f"    -> {verdict}")
    w("")
    return "\n".join(L), overall, stats


# ═══════════════════════════════════════════════════════════════════════════
# BUCKETS
# ═══════════════════════════════════════════════════════════════════════════

def bucket_survivors(j, min_conf):
    s = j[j["set"] == "survivor"].copy()
    conf = pd.to_numeric(s["judge_confidence"], errors="coerce")

    is_err = (s["judge_verdict"] == PARSE_ERROR)
    low = (~is_err) & (conf.notna()) & (conf < min_conf)
    unsure = is_err | low

    true_flip = s[(s["judge_verdict"] == DIFF) & (~unsure)]
    mislabel  = s[(s["judge_verdict"] == SAME) & (~unsure)]
    needs_eye = s[unsure]
    return s, true_flip, mislabel, needs_eye


def print_bucket(title, sub, note=""):
    print("-" * 78)
    print(f"  {title}: {len(sub)}")
    if note:
        print(f"  {note}")
    print("-" * 78)
    if sub.empty:
        print("    (none)")
        print()
        return
    for _, r in sub.sort_values("min_entail", ascending=False).iterrows():
        conf = r["judge_confidence"]
        conf_s = f"{conf:.2f}" if pd.notna(conf) else " n/a"
        print(f"    [min_entail={r['min_entail']:.3f} cos={r['cosine']:.3f} "
              f"conf={conf_s}]")
        print(f"      A: {r['query_a']}")
        print(f"      B: {r['query_b']}")
        print(f"      judge: {r['judge_reason']}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# SEPARABILITY UNDER CORRECTED LABELS
# ═══════════════════════════════════════════════════════════════════════════

def scenario(scores, move_ids, label):
    """
    Recompute NLI min-entail AUC(A vs D) with `move_ids` reassigned from Cat D
    to Cat A. Reuses nli_separability.analyse_signal so the statistic is
    identical to the headline run's.
    """
    df = scores[scores["category"].isin([POS_CAT, NEG_CAT])].copy()
    move = set(move_ids)
    df["eff"] = np.where(df["pair_id"].isin(move) & (df["category"] == NEG_CAT),
                         POS_CAT, df["category"])

    a = df.loc[df["eff"] == POS_CAT, "min_entail"].values
    d = df.loc[df["eff"] == NEG_CAT, "min_entail"].values
    if len(a) == 0 or len(d) == 0:
        return None

    bins = np.linspace(min(a.min(), d.min()), max(a.max(), d.max()), N_BINS + 1)
    st = analyse_signal(label, a, d, bins)
    st["n_a"], st["n_d"], st["n_moved"] = len(a), len(d), len(move)
    return st


def print_scenarios(rows):
    print("=" * 78)
    print("SEPARABILITY UNDER THREE LABELINGS  (NLI min-entailment, Cat A vs Cat D)")
    print("=" * 78)
    print(f"  {'scenario':<34}{'n_A':>6}{'n_D':>6}{'moved':>7}{'AUC':>9}{'bal.acc':>9}")
    print("  " + "-" * 69)
    for tag, st in rows:
        if st is None:
            print(f"  {tag:<34}{'—':>6}{'—':>6}{'—':>7}{'—':>9}{'—':>9}")
            continue
        print(f"  {tag:<34}{st['n_a']:>6}{st['n_d']:>6}{st['n_moved']:>7}"
              f"{st['auc']:>9.4f}{st['best']['balanced_acc']:>9.4f}")
    print()
    for tag, st in rows:
        if st is not None:
            print(f"    {tag}: {interpret_auc(st['auc'])}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

PREDICTION = (
    "PREDICTED: a meaningful fraction of NLI's Cat D 'false positives' are\n"
    "           same-answer synonym pairs (mislabels), so LLM-corrected AUC > 0.688\n"
    "           - i.e. the residual true-flip set is SMALLER than 98."
)


def main():
    p = argparse.ArgumentParser(
        description="Audit the Cat D pairs NLI keeps: true intent flips vs mislabels, "
                    "and recompute A-vs-D separability under corrected labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--scores", default=None,
                   help="scores CSV from nli_separability.py "
                        "(default: results/nli_separability_scores.csv, else _declarative)")
    p.add_argument("--judge-model", dest="judge_model", default=None,
                   help="Ollama model for the judge (default: strongest installed; "
                        f"never auto-selects {sorted(DEGENERATE_JUDGES)})")
    p.add_argument("--keep-threshold", dest="keep_threshold", type=float,
                   default=DEFAULT_KEEP_THRESHOLD,
                   help=f"min_entail at/above which NLI KEEPS the pair "
                        f"(default: {DEFAULT_KEEP_THRESHOLD:g}, the v2 CLI default)")
    p.add_argument("--control-n", dest="control_n", type=int, default=30,
                   help="pairs per control set (default: 30)")
    p.add_argument("--min-confidence", dest="min_conf", type=float, default=0.6,
                   help="judge confidence below this goes to the needs-human bucket "
                        "(default: 0.6)")
    p.add_argument("--recompute", action="store_true",
                   help="rejudge everything, ignoring cached judgments "
                        "(human_verdict entries are still preserved)")
    args = p.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "catd_audit_judgments.csv")

    print("=" * 78)
    print("CAT D SURVIVOR AUDIT — is the measured NLI AUC a floor or a ceiling?")
    print("=" * 78)
    scores, _ = load_scores(args.scores)

    ok, available = check_ollama()
    if not ok:
        sys.exit("ERROR: Ollama is not reachable at http://localhost:11434\n"
                 "       start it with:  ollama serve\n"
                 "       then verify:    ollama list")
    judge = pick_judge(args.judge_model, available)
    print(f"  ollama : reachable, models installed = {available}")
    print(f"  judge  : {judge}   (temperature=0, seed={SEED}, format=json)")
    if judge == FALLBACK_JUDGE:
        print(f"  ** NOTE: {FALLBACK_JUDGE} is a 2B model making a subtle "
              f"answer-equivalence call.")
        print(f"           The control agreement rate below is what tells you whether "
              f"to believe it.")
    print()

    rng = np.random.RandomState(SEED)
    todo = build_sets(scores, args.keep_threshold, args.control_n, rng)
    print()

    print("=" * 78)
    print("[CENTRAL CLAIM CHECK] prediction stated BEFORE judging")
    print("=" * 78)
    for line in PREDICTION.splitlines():
        print("  " + line)
    print()

    j = run_judgments(todo, judge, out_path, args.recompute)
    j.to_csv(out_path, index=False)
    print(f"\n  wrote {os.path.relpath(out_path, HERE)}  ({len(j)} rows)")
    print(f"  fill in the 'human_verdict' column ({SAME} / {DIFF}) to enable "
          f"scenario (iii).")
    print()

    # ── judge reliability first: it gates how much the buckets mean ────────
    ctrl_text, ctrl_overall, _ = control_report(j)
    print(ctrl_text)

    # ── buckets ───────────────────────────────────────────────────────────
    surv, true_flip, mislabel, needs_eye = bucket_survivors(j, args.min_conf)
    print("=" * 78)
    print(f"SURVIVOR BUCKETS  ({len(surv)} Cat D pairs NLI keeps at "
          f"min_entail >= {args.keep_threshold:g})")
    print("=" * 78)
    print()
    print_bucket("TRUE INTENT FLIP (NLI failure — LRD target)", true_flip,
                 "one cached answer does NOT serve both; NLI kept them anyway")
    print_bucket("LIKELY MISLABEL (NLI correct, dataset label wrong)", mislabel,
                 "one cached answer serves both; these deflate the measured AUC")
    print_bucket("PARSE_ERROR / low-confidence (needs human eyes)", needs_eye,
                 f"judge failed to answer, or confidence < {args.min_conf:g}")

    # ── three scenarios ───────────────────────────────────────────────────
    llm_move = surv.loc[surv["judge_verdict"] == SAME, "pair_id"].tolist()
    llm_move_hc = mislabel["pair_id"].tolist()

    # fillna BEFORE astype(str): on pandas 3.x astype(str) preserves NaN rather
    # than rendering it as the string "nan", so an all-empty column would
    # otherwise read as populated and silently enable scenario (iii).
    human_col = (j["human_verdict"].fillna("").astype(str).str.strip()
                 .replace({"nan": ""}).map(normalise_verdict))

    # A typo must never be silently read as 'different_answer' — that would
    # move a pair the wrong way and corrupt the one citable number.
    bad = sorted({v for v in human_col if v not in ("", SAME, DIFF)})
    if bad:
        sys.exit(f"ERROR: unrecognised human_verdict value(s): {bad}\n"
                 f"       allowed: {SAME!r} or {DIFF!r} (or leave blank).\n"
                 f"       Case, spaces and hyphens are normalised, so 'Same Answer'\n"
                 f"       and 'different-answer' are fine; anything else is not, and\n"
                 f"       is refused rather than guessed at.\n"
                 f"       fix them in {os.path.relpath(out_path, HERE)} and re-run.")

    has_human = bool((human_col != "").any())

    surv_mask = j["set"] == "survivor"
    n_surv_labelled = int((surv_mask & (human_col != "")).sum())
    human_move = (j.loc[surv_mask & (human_col == SAME), "pair_id"].tolist()
                  if has_human else None)

    rows = [
        ("(i)   ORIGINAL labels", scenario(scores, [], "original")),
        ("(ii)  LLM-CORRECTED (all same_answer)", scenario(scores, llm_move, "llm")),
        (f"      + only conf>={args.min_conf:g}", scenario(scores, llm_move_hc, "llm_hc")),
        ("(iii) HUMAN-CORRECTED",
         scenario(scores, human_move, "human") if has_human else None),
    ]
    print_scenarios(rows)

    if not has_human:
        print("  (iii) SKIPPED: the human_verdict column is empty. Fill it in "
              f"{os.path.relpath(out_path, HERE)}")
        print("        and re-run to get the citable number.")
        print()
    elif n_surv_labelled < len(surv):
        # A partially-filled column silently treats unlabelled survivors as
        # true flips, which biases (iii) downward. Say so rather than let the
        # number be read as complete.
        print(f"  ** WARNING: (iii) is PARTIAL — only {n_surv_labelled}/{len(surv)} "
              f"survivors have a human_verdict.")
        print(f"     The {len(surv) - n_surv_labelled} unlabelled survivors were left "
              f"in Cat D, which biases (iii) DOWNWARD.")
        print(f"     Do not cite it until all {len(surv)} are labelled.")
        print()
    else:
        print(f"  (iii) is COMPLETE: all {len(surv)} survivors carry a human_verdict.")
        print()

    # ── central claim check ───────────────────────────────────────────────
    base = rows[0][1]
    llm  = rows[1][1]
    n_flip, n_mis, n_eye = len(true_flip), len(mislabel), len(needs_eye)

    print("=" * 78)
    print("[CENTRAL CLAIM CHECK]")
    print("=" * 78)
    for line in PREDICTION.splitlines():
        print("  " + line)
    print()
    print(f"  ACTUAL:")
    print(f"    survivors judged            : {len(surv)}")
    print(f"      TRUE INTENT FLIP          : {n_flip}")
    print(f"      LIKELY MISLABEL           : {n_mis}")
    print(f"      needs human eyes          : {n_eye}")
    print(f"    AUC original                : {base['auc']:.4f}")
    if llm:
        print(f"    AUC LLM-corrected           : {llm['auc']:.4f}  "
              f"(moved {llm['n_moved']} pairs D->A)")
        delta = llm["auc"] - base["auc"]
        print(f"    delta                       : {delta:+.4f}")
    print(f"    judge control agreement     : {ctrl_overall:.1%}")
    print()

    if llm is None:
        verdict = "VERDICT: INCONCLUSIVE - no scenario could be computed."
    elif not np.isfinite(ctrl_overall) or ctrl_overall < 0.70:
        verdict = (f"VERDICT: INCONCLUSIVE - the judge failed its own control set "
                   f"({ctrl_overall:.1%} agreement), so its {n_mis} 'mislabel' calls "
                   f"cannot be trusted either way. The bucket lists are still useful "
                   f"as a triage queue for human review, but neither direction of the "
                   f"claim is established. Scenario (iii) is the only path to a number.")
    elif n_mis > n_flip and (llm["auc"] - base["auc"]) > 0.02:
        verdict = (f"VERDICT: CLAIM HOLDS - {n_mis} of {len(surv)} survivors are "
                   f"same-answer mislabels, and correcting them raises AUC "
                   f"{base['auc']:.3f} -> {llm['auc']:.3f}. The measured AUC is a "
                   f"FLOOR: dataset label noise was hiding NLI's real strength. The "
                   f"true-flip workload is {n_flip}, not {len(surv)}.")
    elif (llm["auc"] - base["auc"]) > 0.02:
        verdict = (f"VERDICT: CLAIM PARTIALLY HOLDS - mislabels exist ({n_mis}) and "
                   f"correcting them lifts AUC {base['auc']:.3f} -> {llm['auc']:.3f}, "
                   f"but true flips ({n_flip}) still outnumber them. 0.688 is a mild "
                   f"floor, not a big understatement.")
    else:
        verdict = (f"VERDICT: CLAIM FAILS - only {n_mis} survivors look like mislabels "
                   f"and AUC barely moves ({base['auc']:.3f} -> {llm['auc']:.3f}). The "
                   f"survivors are largely REAL intent flips, so 0.688 is roughly "
                   f"honest and the {n_flip}-pair true-flip set is the genuine LRD "
                   f"workload.")
    print("  " + verdict)
    print()

    # ── circularity disclaimer ────────────────────────────────────────────
    print("=" * 78)
    print("CIRCULARITY DISCLAIMER — do not skip")
    print("=" * 78)
    print("  Relabelling data with an LLM and then evaluating on the relabelled data")
    print("  is circular. An LLM judge that shares blind spots with the NLI model")
    print("  will 'confirm' NLI by construction, and this judge is a small local")
    print("  model, not an oracle.")
    print()
    print("  Therefore:")
    print("    - scenario (ii) is SUGGESTIVE ONLY. Do not cite it in the paper.")
    print("    - scenario (iii) is the citable number, and it requires a human to")
    print(f"      fill the human_verdict column in {os.path.relpath(out_path, HERE)}.")
    print("    - the control agreement rate above bounds how much (ii) is worth: a")
    print("      judge that misreads the controls is not evidence about the survivors.")
    print("    - at minimum, spot-check every pair this script calls a MISLABEL before")
    print("      changing any dataset label, since that directly moves the headline.")
    print()


if __name__ == "__main__":
    main()
