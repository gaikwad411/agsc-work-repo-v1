"""
thesis_tables.py - build thesis Tables 5.4, 5.5, 5.6 and Annexure D from result files
=====================================================================================

No experiments run here: every number is read from an existing result file.
  Table 5.4      results/dataset_{6,7,8}_{yake,keybert}_v5_*    (evaluate_agsc_v5.py)
  Table 5.5      results/veto_study/dataset_6_BD_frontier.csv   (veto_study.py)
  Table 5.6      results/veto_study/dataset_9_all_frontier.csv  (veto_study.py)
  Table D.1-D.3  results/dataset_5_{yake,keybert}_v5_*          (evaluate_agsc_v5.py)
  Table D.4-D.5  the two veto_study frontiers, all targets
  Table D.6      LLM judgments on the Banking77 replay (llm_veto.py caches)

Output: results/thesis_tables.md and results/thesis_tables.html
(open the .html in a browser or Word and copy the tables into the thesis).

Usage: python thesis_tables.py
"""

import glob
import json
import os

import numpy as np
import pandas as pd

R = "results"
VS = os.path.join(R, "veto_study")
SYSTEM_ORDER = ["GPTCache (legacy)", "GPTCache (matched)", "GPTCache (CV-tuned)",
                "AGSC-YAKE", "AGSC-YAKE (CV-tuned)", "AGSC-KeyBERT", "AGSC-KeyBERT (CV-tuned)"]
THESIS_NAME = {"GPTCache (legacy)": "GPTCache (default)", "GPTCache (matched)": "GPTCache (matched)",
               "GPTCache (CV-tuned)": "GPTCache (CV)", "AGSC-YAKE": "AGSC-YAKE",
               "AGSC-YAKE (CV-tuned)": "AGSC-YAKE (CV)", "AGSC-KeyBERT": "AGSC-KeyBERT",
               "AGSC-KeyBERT (CV-tuned)": "AGSC-KeyBERT (CV)"}
VETO_NAME = {"yake_overlap": "YAKE anchor overlap", "keybert_overlap": "KeyBERT anchor overlap",
             "wordnet": "WordNet verb mismatch", "qqp": "QQP cross-encoder",
             "nli_mutual": "NLI, mutual entailment (Eq. 4.6)",
             "nli_onedir": "NLI, one-direction entailment",
             "nli_contra": "NLI, contradiction-only",
             "llm_gpt-4o-mini": "gpt-4o-mini judge (API)", "llm_qwen2_5_3b": "Qwen2.5-3B judge (local)"}
# Anchor latency per lookup is the measured extractor cost of Table 5.7 (measure_latency.py).
ANCHOR_MS = {"yake_overlap": 2.1, "keybert_overlap": 104.7}

# Seed index -> domain (seeds.json). Seeds 11-59 were written in blocks of ten
# per domain; seeds 0-10 were the first, mixed set and are assigned by topic.
DOMAINS = ["Customer service", "Banking and finance", "Government and travel",
           "Health and medical", "Technology", "Investment and payments"]
_FIRST = {0: 4, 1: 2, 2: 0, 3: 0, 4: 1, 5: 1, 6: 3, 7: 0, 8: 0, 9: 2, 10: 0}


def seed_domain(i):
    return DOMAINS[_FIRST[i]] if i in _FIRST else DOMAINS[1 + (i - 10) // 10]


def latest(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise SystemExit(f"missing result: {pattern}")
    return hits[-1]


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def sgn(x, nd=1):
    """Signed number with a true minus sign; -0.0 prints as 0.0."""
    v = round(float(x), nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return (f"+{v:.{nd}f}" if v > 0 else f"−{-v:.{nd}f}")


def ci(lo, hi, nd=1, scale=1.0):
    return f"[{sgn(lo * scale, nd)}, {sgn(hi * scale, nd)}]"


def ms(x):
    if x is None or np.isnan(x):
        return "–"
    return f"{x / 1000:.1f} s" if x >= 1000 else f"{x:.0f} ms" if x >= 10 else f"{x:.1f} ms"


class Doc:
    def __init__(self):
        self.md, self.html, self.tables = [], [], []
        self._title = None

    def title(self, text, note=None):
        self._title = text
        self.md += [f"\n### {text}\n"]
        self.html += [f"<h3>{text}</h3>"]

    def table(self, header, rows, note=None, widths=None):
        self.tables.append({"id": self._title.split(":")[0].replace("Table ", ""), "caption": self._title,
                            "header": list(header), "rows": [[str(c) for c in r] for r in rows],
                            "note": note, "widths": widths})
        self.md += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        th = "".join(f"<th>{h}</th>" for h in header)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        self.html += [f"<table><tr>{th}</tr>{trs}</table>"]
        if note:
            self.md += ["", note]
            self.html += [f"<p class='note'>{note}</p>"]

    def save(self, base):
        with open(base + ".md", "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.md) + "\n")
        css = ("body{font-family:'Times New Roman',serif;font-size:11pt;max-width:1100px}"
               "table{border-collapse:collapse;margin:6px 0 4px}td,th{border:1px solid #000;"
               "padding:3px 7px;text-align:center}th{background:#eee}td:first-child{text-align:left}"
               ".note{font-size:9.5pt;margin:2px 0 18px}")
        with open(base + ".html", "w", encoding="utf-8") as fh:
            fh.write(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                     + "\n".join(self.html) + "</body></html>")
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(self.tables, fh, indent=1, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════════════
# TABLE 5.4
# ═══════════════════════════════════════════════════════════════════════════

def v5_run(dataset, extractor):
    d = latest(os.path.join(R, f"{dataset}_{extractor}_v5_*"))
    cfg = json.load(open(os.path.join(d, "run_config.json")))
    summ = pd.read_csv(os.path.join(d, "summary.csv"))
    return cfg, summ, d


def overall(summ, system, field="f1"):
    r = summ[(summ.system == system) & (summ.category == "Overall")]
    return float(r.iloc[0][field])


def sig_word(lo, hi):
    return "significantly better" if lo > 0 else "significantly worse" if hi < 0 else "not significant"


def table_5_4(doc):
    names = {"dataset_6": "S2: Synthetic (unfiltered)", "dataset_7": "P1: Banking77 pairs",
             "dataset_8": "P2: CLINC150 pairs"}
    rows, notes = [], []
    for ds, label in names.items():
        cy, sy, _ = v5_run(ds, "yake")
        ck, sk, _ = v5_run(ds, "keybert")
        cv_thr = cy["cv_thresholds"]["gptcache"]
        f_y, f_k = overall(sy, "AGSC-YAKE (CV-tuned)"), overall(sk, "AGSC-KeyBERT (CV-tuned)")
        best, best_c, best_cfg = (f_y, "YAKE", cy) if f_y >= f_k else (f_k, "KeyBERT", ck)
        lo, hi = best_cfg["bootstrap_ci"]["CV-tuned vs CV-tuned"]["f1_diff"]
        rows.append([label, f3(cy["ranking"]["cosine_roc_auc"]),
                     f3(overall(sy, "GPTCache (legacy)")),
                     f"{f3(overall(sy, 'GPTCache (CV-tuned)'))} (θ = {min(cv_thr):.2f}–{max(cv_thr):.2f})",
                     f"{f3(best)} ({best_c})", ci(lo, hi, 3)])
        for c, ex, s in ((cy, "YAKE", f_y), (ck, "KeyBERT", f_k)):
            l, h = c["bootstrap_ci"]["CV-tuned vs CV-tuned"]["f1_diff"]
            notes.append(f"{label.split(':')[0]} AGSC-{ex}: CV F1 {s:.3f}, AUC {c['ranking']['agsc_roc_auc']:.3f}, "
                         f"difference vs cosine (CV) 95% CI {ci(l, h, 3)}, {sig_word(l, h)}")
    doc.title("Table 5.4: AGSC Versus Cosine on Unfiltered and Public Pair Sets")
    doc.table(["Dataset", "Cosine AUC", "Cosine F1 (θ = 0.7)", "Cosine F1 (CV)",
               "Best AGSC F1 (CV)", "AGSC − cosine F1, 95% CI"], rows, widths=[1800, 850, 1000, 1850, 1400, 1694], note=
              "CV: threshold chosen by 5-fold cross-validation, stratified by category (range across folds). "
              "Best AGSC: the better of AGSC-YAKE and AGSC-KeyBERT under CV. CI: paired, category-stratified "
              "bootstrap (1,000 resamples) of the F1 difference against cosine (CV). P2 has no Category D pairs "
              "(no different-intent CLINC150 pair reached cosine 0.65). Per extractor: " + "; ".join(notes) + ".")


# ═══════════════════════════════════════════════════════════════════════════
# TABLES 5.5 / 5.6 (+ D.4 / D.5)
# ═══════════════════════════════════════════════════════════════════════════

def frontier(name):
    return pd.read_csv(os.path.join(VS, f"{name}_frontier.csv"))


def veto_latency(col, row, name):
    """Anchor: Table 5.7 extractor cost. NLI / QQP: the latency measured in the original
    nli_veto.py run on the same dataset (the figure quoted in the text and Table 5.7);
    every NLI rule comes from the same two forward passes, so they share one latency."""
    if col in ANCHOR_MS:
        return ANCHOR_MS[col]
    if col == "qqp" or col.startswith("nli_"):
        run = json.load(open(os.path.join(latest(os.path.join(R, f"{name.split('_')[0]}_{name.split('_')[1]}_veto_*")),
                                          "summary.json")))
        return run["models"]["qqp" if col == "qqp" else "nli"]["latency"]["mean_ms"]
    return row["latency_mean_ms"]


_SCORES = {}


def seed_stability(name, col, frac=0.8, seeds=range(5)):
    """How many of five CV fold seeds give a significant reduction / increase."""
    import nli_veto as nv
    if name not in _SCORES:
        _SCORES[name] = pd.read_csv(os.path.join(VS, f"{name}_scores.csv"))
    s = _SCORES[name]
    y, cos, d = s.y.to_numpy(), s.cos.to_numpy(), (s.category == "D").to_numpy()
    better = worse = 0
    for seed in seeds:
        pb, pv = nv.cv_eval(cos, s[col].to_numpy(), y, frac, seed=seed)
        lo, hi = nv.bootstrap_diff(pb, pv, d)
        better += hi < 0
        worse += lo > 0
    return better, worse


def sig_cell(r, name=None):
    verdict = "No" if not r["significant"] else ("Yes" if r["diff"] < 0 else "Worse")
    if name is None:
        return verdict
    better, worse = seed_stability(name, r["verifier"], r["target"])
    return f"{verdict} ({worse if verdict == 'Worse' else better}/5)"


def table_5_5(doc):
    f = frontier("dataset_6_BD")
    t = f[f.target == 0.8]
    base = t.iloc[0]
    order = ["yake_overlap", "keybert_overlap", "wordnet", "qqp", "nli_mutual", "nli_onedir", "nli_contra"]
    rows = [["None (cosine gate only)", pct(base.cos_kept), pct(base.cos_catD_served), "–", "–", "–"]]
    for col in order:
        r = t[t.verifier == col].iloc[0]
        rows.append([VETO_NAME[col], pct(r.veto_kept), pct(r.veto_catD_served),
                     f"{sgn(100 * r['diff'])} {ci(r.ci_lo, r.ci_hi, 1, 100)}",
                     sig_cell(r, "dataset_6_BD"), ms(veto_latency(col, r, "dataset_6_BD"))])
    doc.title("Table 5.5: Verification Vetoes on Synthetic Near-Misses (Unfiltered Set S2, 80% of Correct Hits Kept)")
    doc.table(["Veto", "Correct hits kept", "Category D served", "Change vs cosine, pts (95% CI)",
               "Significant?", "Latency per pair"], rows, widths=[2300, 950, 950, 2094, 1300, 1000], note=
              f"S2, Categories B (704 same-intent pairs) and D (278 near-miss pairs). The cosine gate θg "
              f"(0.50–0.95) and the veto threshold t (0–1, step 0.02) are chosen on training folds to keep at "
              f"least 80% of correct hits with the fewest Category D pairs served, and scored on held-out folds "
              f"(5-fold CV, repeated 5 times). CI: paired bootstrap over Category D pairs (1,000 resamples); "
              f"significant if the CI excludes 0. In brackets: in how many of five CV fold seeds (0–4) the change is significant in the same direction (seed 0 is the value shown). Latency: CPU, batch size 1, mean over 100 pairs after a warm-up call; anchor "
              f"latencies are the extractor costs of Table 5.7. CPU timings vary between runs: re-measured in "
              f"the run behind this table, NLI took about 440–495 ms and QQP 77–88 ms per pair.")


def table_5_6(doc):
    f = frontier("dataset_9_all")
    t = f[f.target == 0.8]
    base = t.iloc[0]
    order = ["qqp", "nli_mutual", "nli_onedir", "nli_contra", "llm_gpt-4o-mini", "llm_qwen2_5_3b",
             "wordnet", "yake_overlap", "keybert_overlap"]
    rows = [["None (cosine only)", "100%", pct(base.cos_catD_served), "–", "–", "–"]]
    for col in order:
        r = t[t.verifier == col].iloc[0]
        kept = pct(r.binary_kept) if not np.isnan(r.binary_kept) else "–"
        rows.append([VETO_NAME[col], kept, pct(r.veto_catD_served),
                     f"{sgn(100 * r['diff'])} {ci(r.ci_lo, r.ci_hi, 1, 100)}",
                     sig_cell(r, "dataset_9_all"), ms(veto_latency(col, r, "dataset_9_all"))])
    doc.title("Table 5.6: Verification Vetoes on the Banking77 Cache Replay (R1)")
    doc.table(["Veto", "Correct hits kept", "Category D served at 80% kept", "Change vs cosine, pts (95% CI)",
               "Significant?", "Latency"], rows, widths=[2300, 950, 1050, 2000, 1300, 994], note=
              "R1: 3,073 Banking77 test queries looked up against a cache of 9,999 training queries (top-1 "
              f"neighbour); 210 lookups are Category D (different intent label, cosine ≥ 0.65). Correct hits kept: "
              "share of same-intent top-1 hits the verifier lets through as a plain binary decision (cut-off 0.5 "
              "for NLI, QQP and the LLM judges; WordNet vetoes only when no main verb matches; anchor overlaps "
              "have no natural cut-off). Category D served at 80% kept: cosine gate and veto threshold tuned on "
              f"training folds as in Table 5.5 (cosine-only baseline at the same target: kept {pct(base.cos_kept)}). "
              "Significance and the bracketed fold-seed count as in Table 5.5. LLM latency is the measured API / local round trip.")


def veto_appendix(doc, name, title, order):
    f = frontier(name)
    rows = []
    for tgt in sorted(f.target.unique(), reverse=True):
        t = f[f.target == tgt]
        b = t.iloc[0]
        rows.append([f"{tgt:.0%}", "None (cosine only)", pct(b.cos_kept), pct(b.cos_catD_served), "–", "–"])
        for col in order:
            r = t[t.verifier == col].iloc[0]
            rows.append([f"{tgt:.0%}", VETO_NAME[col], pct(r.veto_kept), pct(r.veto_catD_served),
                         f"{sgn(100 * r['diff'])} {ci(r.ci_lo, r.ci_hi, 1, 100)}", sig_cell(r)])
    doc.title(title)
    doc.table(["Target kept", "Veto", "Correct hits kept (held-out)", "Category D served",
               "Change, pts (95% CI)", "Significant?"], rows, widths=[750, 2500, 1150, 1050, 1944, 1200], note=
              "Same protocol as Tables 5.5 and 5.6. The cosine gate cannot be raised to an exact share of "
              "correct hits, so the held-out share kept can sit slightly above the target.")


# ═══════════════════════════════════════════════════════════════════════════
# ANNEXURE D.1-D.3 (synthetic benchmark S1)
# ═══════════════════════════════════════════════════════════════════════════

def s1_summary():
    _, sy, dy = v5_run("dataset_5", "yake")
    _, sk, dk = v5_run("dataset_5", "keybert")
    summ = pd.concat([sy, sk[sk.system.str.startswith("AGSC")]], ignore_index=True)
    ry = pd.read_csv(os.path.join(dy, "all_results.csv"))
    rk = pd.read_csv(os.path.join(dk, "all_results.csv"))
    preds = ry[[c for c in ry.columns if c.startswith("pred_")]].copy()
    for c in rk.columns:
        if c.startswith("pred_agsc"):
            preds[c] = rk[c].values
    assert (ry.query_b.values == rk.query_b.values).all()
    return summ, ry[["query_a", "query_b", "category", "ground_truth"]], preds


SHORT_DOMAIN = ["Customer service", "Banking & finance", "Govt. & travel", "Health & medical", "Tech.",
                "Invest. & payments", "All"]
DOMAIN_LEGEND = ("Govt. & travel: government and travel; Tech.: technology; Invest. & payments: investment and "
                 "payments.")
SYSTEM_THR = {"GPTCache (legacy)": "θ = 0.7", "GPTCache (matched)": "θ = 0.5", "GPTCache (CV-tuned)": "CV",
              "AGSC-YAKE": "τh = 0.5", "AGSC-YAKE (CV-tuned)": "CV", "AGSC-KeyBERT": "τh = 0.5",
              "AGSC-KeyBERT (CV-tuned)": "CV"}
PRED_COL = {"GPTCache (legacy)": "pred_gptcache_legacy", "GPTCache (matched)": "pred_gptcache_matched",
            "GPTCache (CV-tuned)": "pred_gptcache_cv_tuned", "AGSC-YAKE": "pred_agsc_yake",
            "AGSC-YAKE (CV-tuned)": "pred_agsc_yake_cv_tuned", "AGSC-KeyBERT": "pred_agsc_keybert",
            "AGSC-KeyBERT (CV-tuned)": "pred_agsc_keybert_cv_tuned"}


def table_d1(doc, summ):
    rows = []
    for s in SYSTEM_ORDER:
        sub = summ[summ.system == s].set_index("category")
        thr = sub.iloc[0]["threshold"]
        for cat in ["A", "B", "C", "D", "Overall"]:
            r = sub.loc[cat]
            tp, fp, fn, tn = int(r.TP), int(r.FP), int(r.FN), int(r.TN)
            # P/R/F1 from the counts: summary.csv stores 4 decimals, and rounding those
            # again to 3 can be off by one (0.65753 -> 0.6575 -> 0.657).
            prec = tp / (tp + fp) if tp + fp else np.nan
            rec = tp / (tp + fn) if tp + fn else np.nan
            f1 = np.nan if np.isnan(prec) or np.isnan(rec) else (2 * prec * rec / (prec + rec) if prec + rec else 0.0)
            rows.append([THESIS_NAME[s] if cat == "A" else "", str(thr).replace("-", "–") if cat == "A" else "", cat,
                         tp, fp, fn, tn, f3(prec), f3(rec), f3(f1)])
    doc.title("Table D.1: Per-Category Results for Every System in Table 5.1 (S1, 400 Pairs per Category)")
    doc.table(["System", "Threshold", "Category", "TP", "FP", "FN", "TN", "P", "R", "F1"], rows, widths=[1900, 1300, 900, 600, 600, 600, 600, 698, 698, 698], note=
              "Categories A and B contain only same-intent pairs and C and D only different-intent pairs, so "
              "within one category recall is undefined for C and D and precision is 1 (A, B) or 0 (C, D) "
              "whenever any hit is made; n/a marks undefined values. For C and D the informative number is "
              "FP / 400, the share of wrong-intent pairs served.")


def domain_tables(doc, base, preds):
    seeds = json.load(open("seeds.json", encoding="utf-8"))["seed_queries"]
    idx = {q: i for i, q in enumerate(seeds)}
    dom = base.query_a.map(lambda q: seed_domain(idx[q]))
    y = base.ground_truth.to_numpy()
    n_seeds = pd.Series([seed_domain(i) for i in range(len(seeds))]).value_counts()

    def f1(m, p):
        tp = ((y == 1) & (p == 1) & m).sum()
        fp = ((y == 0) & (p == 1) & m).sum()
        fn = ((y == 1) & (p == 0) & m).sum()
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan

    cols = DOMAINS + ["All domains"]
    masks = {d: (np.ones(len(base), bool) if d == "All domains" else (dom == d).to_numpy()) for d in cols}
    cat = base.category.to_numpy()
    rows_f1 = [["Seeds", ""] + [str(len(seeds) if d == "All domains" else int(n_seeds[d])) for d in cols],
               ["Pairs", ""] + [str(int(masks[d].sum())) for d in cols]]
    rows_ad = []
    for s_ in SYSTEM_ORDER:
        p = preds[PRED_COL[s_]].to_numpy()
        thr = SYSTEM_THR[s_]
        rows_f1.append([THESIS_NAME[s_], thr] + [f3(f1(masks[d], p)) for d in cols])
        rows_ad.append([THESIS_NAME[s_], "A hits"] +
                       [f"{int(p[masks[d] & (cat == 'A')].sum())}/{int((masks[d] & (cat == 'A')).sum())}" for d in cols])
        rows_ad.append(["", "D FP"] +
                       [f"{int(p[masks[d] & (cat == 'D')].sum())}/{int((masks[d] & (cat == 'D')).sum())}" for d in cols])
    doc.title("Table D.2: Overall F1 by Domain on S1")
    doc.table(["System", "Setting"] + SHORT_DOMAIN, rows_f1,
              widths=[1300, 805] + [927] * 7, note=
              "Domain of a pair = domain of its seed query. Seeds 11–59 were written in blocks of ten per "
              "domain; the first eleven seeds (0–10) were a mixed set and are assigned by topic, which is why "
              "seed counts are uneven. Category A and D pair counts per domain are the denominators in Table D.3. " + DOMAIN_LEGEND + " Thresholds as in Table 5.1.")
    doc.title("Table D.3: Category A Hits and Category D False Positives by Domain on S1")
    doc.table(["System", "Metric"] + SHORT_DOMAIN, rows_ad,
              widths=[1350, 650] + [942] * 7, note=
              "A hits: Category A correct hits / Category A pairs (higher is better). D FP: Category D false "
              "positives / Category D pairs (lower is better). Domains as in Table D.2.")


# ═══════════════════════════════════════════════════════════════════════════
# ANNEXURE D.6 - genuine near-miss pairs in the Banking77 replay
# ═══════════════════════════════════════════════════════════════════════════

def table_d6(doc):
    s = pd.read_csv(os.path.join(VS, "dataset_9_all_scores.csv"))
    d = s[(s.category == "D")]
    both = d[(d["llm_gpt-4o-mini"] < 0.5) & (d["llm_qwen2_5_3b"] < 0.5)].copy()
    both = both.sort_values(["intent_a", "cos"], ascending=[True, False])
    rows = [[i + 1, r.query_a, r.query_b, r.intent_a, r.intent_b, f"{r.cos:.3f}",
             f"{r['llm_gpt-4o-mini']:.2f}"]
            for i, (_, r) in enumerate(both.iterrows())]
    n_d = len(d)
    doc.title(f"Table D.6: The {len(both)} Banking77 Replay Lookups Judged a Different Request by Both LLM Judges")
    doc.table(["#", "New query", "Nearest cached query", "Intent (new)", "Intent (cached)", "cos",
               "P(YES)"], rows, widths=[330, 2050, 2050, 1400, 1400, 560, 804], note=
              f"Out of {n_d} Category D lookups (different intent label, cosine ≥ 0.65) among 3,073 lookups "
              f"({100 * len(both) / 3073:.1f}% of all lookups). cos: cosine similarity; P(YES): gpt-4o-mini judge score. Both gpt-4o-mini (P(YES) < 0.5) and Qwen2.5-3B "
              f"(answer NO) call these a different request.")


def main():
    doc = Doc()
    doc.md.append("# Thesis tables (generated by thesis_tables.py)")
    doc.html.append("<h2>Thesis tables (generated by thesis_tables.py)</h2>")
    table_5_4(doc)
    table_5_5(doc)
    table_5_6(doc)
    summ, base, preds = s1_summary()
    doc.md.append("\n## Annexure D: Extended Result Tables")
    doc.html.append("<h2>Annexure D: Extended Result Tables</h2>")
    table_d1(doc, summ)
    domain_tables(doc, base, preds)
    veto_appendix(doc, "dataset_6_BD", "Table D.4: Verification Vetoes on S2 at 95%, 90% and 80% of Correct Hits Kept",
                  ["yake_overlap", "keybert_overlap", "wordnet", "qqp", "nli_mutual", "nli_onedir", "nli_contra"])
    veto_appendix(doc, "dataset_9_all", "Table D.5: Verification Vetoes on the Banking77 Replay (R1) at 95%, 90% and 80% of Correct Hits Kept",
                  ["qqp", "nli_mutual", "nli_onedir", "nli_contra", "llm_gpt-4o-mini", "llm_qwen2_5_3b",
                   "wordnet", "yake_overlap", "keybert_overlap"])
    table_d6(doc)
    out = os.path.join(R, "thesis_tables")
    doc.save(out)
    print(f"Saved {out}.md and {out}.html")


if __name__ == "__main__":
    main()
