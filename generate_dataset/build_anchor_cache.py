"""
Phase 0/1 support — computes anchor overlap ONCE per pair per extractor by
reusing get_anchors / compute_anchor_similarity from evaluate_agsc_v4.py
(no reimplementation, per protocol). This lets the Phase 2 alpha/tau_h/tau_a
grid sweep be pure arithmetic on cached (cosine, overlap) pairs instead of
re-extracting anchors for every grid point.

Output: anchor_cache.csv with columns:
  pair_id, category, query_a, query_b, label, cosine,
  overlap_yake, overlap_keybert
"""
import sys
import time
import glob
import pandas as pd

sys.path.insert(0, ".")
import evaluate_agsc_v4 as agsc  # noqa: E402  (reused, not reimplemented)

DATASET_DIR = "datasets/dataset_4"


def load_dataset_4():
    frames = []
    for cat in ["A", "B", "C", "D"]:
        df = pd.read_csv(f"{DATASET_DIR}/cat_{cat}.csv")
        assert list(df["category"].unique()) == [cat], f"unexpected category values in cat_{cat}.csv"
        frames.append(df)
    full = pd.concat(frames, ignore_index=True).reset_index(drop=True)
    full["pair_id"] = [f"{c}-{i:03d}" for i, c in enumerate(full["category"])]
    # renumber pair_id per-category cleanly
    full["pair_id"] = full.groupby("category").cumcount()
    full["pair_id"] = full["category"] + "-" + full["pair_id"].astype(str).str.zfill(3)
    return full


def main():
    df = load_dataset_4()
    assert len(df) == 800
    assert df["category"].value_counts().to_dict() == {"A": 200, "B": 200, "C": 200, "D": 200}

    rows = []
    t0 = time.time()
    for i, row in df.iterrows():
        qa, qb = str(row["query_a"]), str(row["query_b"])

        anchors_a_yake = agsc.get_anchors(qa, method="yake")
        anchors_b_yake = agsc.get_anchors(qb, method="yake")
        overlap_yake = agsc.compute_anchor_similarity(anchors_a_yake, anchors_b_yake, method="yake")

        anchors_a_kb = agsc.get_anchors(qa, method="keybert")
        anchors_b_kb = agsc.get_anchors(qb, method="keybert")
        overlap_keybert = agsc.compute_anchor_similarity(anchors_a_kb, anchors_b_kb, method="keybert")

        rows.append({
            "pair_id": row["pair_id"],
            "category": row["category"],
            "query_a": qa,
            "query_b": qb,
            "label": int(bool(row["intent_equivalent"])),
            "cosine": float(row["cosine_similarity"]),
            "overlap_yake": round(float(overlap_yake), 6),
            "overlap_keybert": round(float(overlap_keybert), 6),
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(df)}  ({time.time()-t0:.0f}s elapsed)")

    out = pd.DataFrame(rows)
    out.to_csv("anchor_cache.csv", index=False)
    print(f"\nWrote anchor_cache.csv  ({len(out)} rows, {time.time()-t0:.0f}s)")

    print("\nOverlap distribution by category (for tau_a selection):")
    print(out.groupby("category")[["overlap_yake", "overlap_keybert"]].describe().T)


if __name__ == "__main__":
    main()
