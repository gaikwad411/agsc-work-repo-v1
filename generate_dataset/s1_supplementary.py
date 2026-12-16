"""
s1_supplementary.py - two S1 numbers quoted in thesis Sections 5.1 and 5.2
=========================================================================
Reads the per-pair outputs of evaluate_agsc_v5.py on S1 (dataset_5) and computes:

1. Equal-recall comparison (Section 5.2): the cosine threshold that reaches the
   same overall recall as AGSC at tau_h = 0.5, and how many Category D pairs it serves.
2. Stage-1 pre-filter search (Section 5.1): with the PROTOCOL.md grid
   (alpha 0.0-1.0 step 0.1 x tau_h 0.40-0.70 step 0.05 x tau_a in {0, value}),
   the most Category D false positives that switching Stage 1 on (tau_a > 0)
   removes at equal or better Category B retention.

    python s1_supplementary.py
Writes results/s1_supplementary.json.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TAU_A = {"yake": 0.20, "keybert": 0.40}  # PROTOCOL.md, Section 3


def latest(ext):
    runs = sorted(glob.glob(os.path.join(RES, f"dataset_5_{ext}_v5_a0.5_h0.5_*")))
    return pd.read_csv(os.path.join(runs[-1], "all_results.csv")), os.path.basename(runs[-1])


def equal_recall(r, ext):
    pos = r.ground_truth == 1
    pred = r[f"pred_agsc_{ext}"] == 1
    rec = pred[pos].mean()
    cos_pos = np.sort(r.cosine_sim[pos].to_numpy())[::-1]
    thr = float(cos_pos[int(round(rec * len(cos_pos))) - 1])  # highest threshold reaching that recall
    is_d = r.category == "D"
    return {"agsc_recall": float(rec), "agsc_catD_served": int(pred[is_d].sum()),
            "cosine_threshold": round(thr, 4), "cosine_recall": float((r.cosine_sim[pos] >= thr).mean()),
            "cosine_catD_served": int((r.cosine_sim[is_d] >= thr).sum())}


def stage1(r, ext):
    c, o, cat = r.cosine_sim.to_numpy(), r.anchor_overlap.to_numpy(), r.category.to_numpy()
    rows = []
    for a in np.round(np.arange(0.0, 1.0001, 0.1), 1):
        for th in np.round(np.arange(0.40, 0.7001, 0.05), 2):
            for ta in (0.0, TAU_A[ext]):
                hit = (o >= ta) & (a * o + (1 - a) * c >= th)
                rows.append((ta, int(hit[cat == "B"].sum()), int(hit[cat == "D"].sum())))
    df = pd.DataFrame(rows, columns=["tau_a", "B_kept", "D_fp"])
    best = {"removed": 0, "at_B_kept": None}
    for b in sorted(df.B_kept.unique()):
        off = df[(df.tau_a == 0) & (df.B_kept >= b)].D_fp.min()
        on = df[(df.tau_a > 0) & (df.B_kept >= b)].D_fp.min()
        if pd.notna(on) and off - on > best["removed"]:
            best = {"removed": int(off - on), "at_B_kept": int(b)}
    return {"tau_a": TAU_A[ext], "max_catD_fp_removed": best["removed"], "at_B_kept_of_400": best["at_B_kept"]}


def main():
    out = {}
    for ext in ("yake", "keybert"):
        r, run = latest(ext)
        out[ext] = {"source_run": run, "equal_recall": equal_recall(r, ext), "stage1": stage1(r, ext)}
        print(ext, json.dumps(out[ext], indent=2))
    with open(os.path.join(RES, "s1_supplementary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("Saved results/s1_supplementary.json")


if __name__ == "__main__":
    main()
