"""
make_unfiltered_dataset.py - Stage 2a: remove the cosine-band filter
====================================================================

Reads candidates_all.csv from a dataset produced by construct_dataset_v2_1.py
and builds a new dataset in which NO pair was kept or dropped because of its
cosine score.

How it works
  1. Take every candidate that was actually scored (kept or rejected by the
     cosine band). Duplicates and unscored "target_reached" rows are skipped.
  2. The label comes from the prompt that generated the pair, exactly as before:
       prompt A or B -> same intent (True)
       prompt C or D -> different intent (False)
  3. Optionally sample the same number of pairs per prompt (--per-prompt 400),
     so the prompt mix matches dataset_5 and the ONLY difference is the filter.
  4. Assign the category AFTER the fact, from label + cosine, using the same
     0.65 line - for reporting only, nothing is deleted:
       same intent      & cosine <  0.65 -> A
       same intent      & cosine >= 0.65 -> B
       different intent & cosine <  0.65 -> C
       different intent & cosine >= 0.65 -> D
     So the category sizes now show how often each failure mode occurs.

Output: datasets/<next dataset_N>/cat_A.csv ... cat_D.csv (same columns as
before, plus prompt_category and was_kept_in_source) + build_meta.json.
No API calls.

Usage
  python make_unfiltered_dataset.py dataset_5 --per-prompt 400   # recommended
  python make_unfiltered_dataset.py dataset_5                    # use every candidate
"""

import argparse
import json
import os

import pandas as pd

LABEL_BY_PROMPT = {"A": True, "B": True, "C": False, "D": False}
CUT = 0.65  # same line as the generator, used only to name categories


def next_dataset_folder(base="datasets"):
    nums = []
    for d in os.listdir(base):
        if d.startswith("dataset_") and os.path.isdir(os.path.join(base, d)):
            try:
                nums.append(int(d.split("_")[1]))
            except (IndexError, ValueError):
                pass
    path = os.path.join(base, f"dataset_{max(nums) + 1 if nums else 1}")
    os.makedirs(path)
    return path


def post_hoc_category(label, cos):
    if label:
        return "A" if cos < CUT else "B"
    return "D" if cos >= CUT else "C"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", help="source dataset folder under datasets/, e.g. dataset_5")
    p.add_argument("--per-prompt", type=int, default=None,
                   help="sample this many scored candidates per prompt category")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    src = os.path.join("datasets", args.source, "candidates_all.csv")
    cand = pd.read_csv(src)
    n_total = len(cand)

    # 1. scored candidates only
    cand = cand[pd.to_numeric(cand["cosine_similarity"], errors="coerce").notna()].copy()
    cand["cosine_similarity"] = cand["cosine_similarity"].astype(float)
    cand = cand.rename(columns={"category": "prompt_category", "kept": "was_kept_in_source"})
    cand["was_kept_in_source"] = cand["was_kept_in_source"].astype(str).str.lower() == "true"

    # safety: drop exact repeats of the same pair within a prompt category
    before = len(cand)
    cand = cand.drop_duplicates(["prompt_category", "query_a", "query_b"])
    n_repeat = before - len(cand)

    scored_per_prompt = cand["prompt_category"].value_counts().sort_index().to_dict()

    # 3. optional equal sampling per prompt
    if args.per_prompt:
        parts = []
        for pc, grp in cand.groupby("prompt_category"):
            if len(grp) < args.per_prompt:
                print(f"  NOTE: prompt {pc} has only {len(grp)} scored candidates; using all")
                parts.append(grp)
            else:
                parts.append(grp.sample(n=args.per_prompt, random_state=args.seed))
        cand = pd.concat(parts, ignore_index=True)

    # 2 + 4. label from prompt, category from label + cosine
    cand["intent_equivalent"] = cand["prompt_category"].map(LABEL_BY_PROMPT)
    cand["category"] = [post_hoc_category(l, c)
                        for l, c in zip(cand["intent_equivalent"], cand["cosine_similarity"])]
    cand["source"] = "gpt-4o-mini-generated-unfiltered"

    out = next_dataset_folder()
    cols = ["query_a", "query_b", "intent_equivalent", "category", "cosine_similarity",
            "source", "prompt_category", "was_kept_in_source"]
    for c in ["A", "B", "C", "D"]:
        cand.loc[cand["category"] == c, cols].to_csv(os.path.join(out, f"cat_{c}.csv"), index=False)

    crosstab = pd.crosstab(cand["prompt_category"], cand["category"])
    meta = {
        "source": src,
        "per_prompt": args.per_prompt,
        "seed": args.seed,
        "cosine_cut_for_naming": CUT,
        "candidates_in_log": n_total,
        "scored_per_prompt": scored_per_prompt,
        "exact_repeats_dropped": n_repeat,
        "pairs_written": len(cand),
        "category_sizes": cand["category"].value_counts().sort_index().to_dict(),
        "prompt_x_category": {k: {kk: int(vv) for kk, vv in v.items()}
                              for k, v in crosstab.to_dict(orient="index").items()},
    }
    with open(os.path.join(out, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Scored candidates per prompt: {scored_per_prompt}")
    print(f"Pairs written: {len(cand)}  ->  {out}")
    print("\nPrompt (rows) vs. post-hoc category (columns):")
    print(crosstab.to_string())
    pos = cand["intent_equivalent"]
    print(f"\nSame-intent pairs below {CUT} (natural Cat A rate): "
          f"{(cand.loc[pos, 'category'] == 'A').mean():.1%}")
    print(f"Different-intent pairs at/above {CUT} (natural Cat D rate): "
          f"{(cand.loc[~pos, 'category'] == 'D').mean():.1%}")
    print(f"\nNext: python evaluate_agsc_v5.py {os.path.basename(out)} --extractor yake --alpha-sweep")


if __name__ == "__main__":
    main()