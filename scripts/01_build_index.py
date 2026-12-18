"""
Step 2 - build the pair index and the splits.

Every manipulated image was made from one real source image. We use BOTH:
the real twin and the manipulated twin. That way the only difference the
model can possibly learn is the pasted anomaly itself.

Hard rule: twins NEVER get separated. Both go to the same split, keyed on
the source image id. Otherwise the model sees the test answers during training.

Also carves out two held-out generalisation sets:
  holdout_unseen_class : real images from the 51 food types that have no fakes
                         -> measures false positives on food never seen as fake
  holdout_clean_real   : the whole Real/validation folder, never used to make
                         any fake -> a pristine real test set

Writes: <FOOD_DATA_ROOT>/prepared/index.csv
"""
import os
import csv
import json
import random
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

ROOT = os.path.join(DATA_ROOT, "Capstone Dataset")
OUTDIR = os.path.join(DATA_ROOT, "prepared")
SEED = 42
VAL_FRAC, TEST_FRAC = 0.10, 0.10

ANOM_ALIASES = {
    "hair_fiber": "hair_strand",
    "dirt_soil": "dirt_grime",
    "spoilage_mold": "mold",
    "plastic_packaging": "plastic_segment",
    "metal_piece": "metal_fragment",
    "insect": "insect_part",
}


def rel_from(parts_path, anchor):
    """Turn an absolute path from another machine into a local relative path."""
    p = parts_path.replace("\\", "/").split("/")
    if anchor not in p:
        return None
    i = len(p) - 1 - p[::-1].index(anchor)
    return os.path.join(*p[i:])


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    manip_root = os.path.join(ROOT, "Manipulated")
    manip_classes = sorted(
        d for d in os.listdir(manip_root) if os.path.isdir(os.path.join(manip_root, d))
    )
    all_real_classes = sorted(os.listdir(os.path.join(ROOT, "Real", "train")))
    unseen_classes = [c for c in all_real_classes if c not in set(manip_classes)]

    rows = []
    missing_src = 0
    missing_out = 0

    for cls in manip_classes:
        mpath = os.path.join(manip_root, cls, "manifest.csv")
        if not os.path.exists(mpath):
            continue
        with open(mpath, newline="", encoding="utf-8", errors="ignore") as fh:
            for r in csv.DictReader(fh):
                src_rel = rel_from(r["source_file"], "Real")
                out_rel = rel_from(r["output_file"], "Manipulated")
                if not src_rel or not out_rel:
                    continue
                src_abs = os.path.join(ROOT, src_rel)
                out_abs = os.path.join(ROOT, out_rel)
                if not os.path.exists(src_abs):
                    missing_src += 1
                    continue
                if not os.path.exists(out_abs):
                    missing_out += 1
                    continue

                sid = os.path.splitext(os.path.basename(src_rel))[0]
                anom = (r.get("anomaly_type") or "multi").strip() or "multi"
                anom = ANOM_ALIASES.get(anom, anom)

                def num(k):
                    v = (r.get(k) or "").strip()
                    try:
                        return int(float(v))
                    except (TypeError, ValueError):
                        return -1

                bbox = [num("bbox_x"), num("bbox_y"), num("bbox_width"), num("bbox_height")]
                rows.append(
                    {
                        "pair_id": f"{cls}/{sid}",
                        "food_class": cls,
                        "real_path": src_rel.replace("\\", "/"),
                        "manip_path": out_rel.replace("\\", "/"),
                        "anomaly_type": anom,
                        "bbox_x": bbox[0],
                        "bbox_y": bbox[1],
                        "bbox_w": bbox[2],
                        "bbox_h": bbox[3],
                    }
                )

    print(f"pairs found: {len(rows)}  (missing source {missing_src}, missing output {missing_out})")

    # --- split by pair_id, stratified per food class so every class appears everywhere
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["food_class"]].append(r)

    rng = random.Random(SEED)
    split_of = {}
    for cls, items in by_class.items():
        items = sorted(items, key=lambda x: x["pair_id"])
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * TEST_FRAC)))
        n_val = max(1, int(round(n * VAL_FRAC)))
        for i, it in enumerate(items):
            if i < n_test:
                s = "test"
            elif i < n_test + n_val:
                s = "val"
            else:
                s = "train"
            split_of[it["pair_id"]] = s

    # --- emit one row per IMAGE (each pair yields a real row and a manipulated row)
    out_rows = []
    for r in rows:
        s = split_of[r["pair_id"]]
        common = {
            "pair_id": r["pair_id"],
            "food_class": r["food_class"],
            "split": s,
            "anomaly_type": r["anomaly_type"],
        }
        out_rows.append(
            dict(common, path=r["real_path"], label=0,
                 bbox_x=-1, bbox_y=-1, bbox_w=-1, bbox_h=-1)
        )
        out_rows.append(
            dict(common, path=r["manip_path"], label=1,
                 bbox_x=r["bbox_x"], bbox_y=r["bbox_y"],
                 bbox_w=r["bbox_w"], bbox_h=r["bbox_h"])
        )

    # --- holdout A: real images from food types that have NO fakes at all
    rng2 = random.Random(SEED + 1)
    per_unseen = 40
    for cls in unseen_classes:
        d = os.path.join(ROOT, "Real", "train", cls)
        fs = sorted(f for f in os.listdir(d) if f.lower().endswith(".jpg"))
        rng2.shuffle(fs)
        for f in fs[:per_unseen]:
            out_rows.append(
                {
                    "pair_id": f"unseen/{cls}/{os.path.splitext(f)[0]}",
                    "food_class": cls,
                    "split": "holdout_unseen_class",
                    "anomaly_type": "none",
                    "path": f"Real/train/{cls}/{f}",
                    "label": 0,
                    "bbox_x": -1, "bbox_y": -1, "bbox_w": -1, "bbox_h": -1,
                }
            )

    # --- holdout B: the pristine Real/validation folder
    vroot = os.path.join(ROOT, "Real", "validation")
    for cls in sorted(os.listdir(vroot)):
        d = os.path.join(vroot, cls)
        if not os.path.isdir(d):
            continue
        for f in sorted(x for x in os.listdir(d) if x.lower().endswith(".jpg")):
            out_rows.append(
                {
                    "pair_id": f"cleanreal/{cls}/{os.path.splitext(f)[0]}",
                    "food_class": cls,
                    "split": "holdout_clean_real",
                    "anomaly_type": "none",
                    "path": f"Real/validation/{cls}/{f}",
                    "label": 0,
                    "bbox_x": -1, "bbox_y": -1, "bbox_w": -1, "bbox_h": -1,
                }
            )

    cols = ["path", "label", "split", "food_class", "pair_id", "anomaly_type",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    idx_path = os.path.join(OUTDIR, "index.csv")
    with open(idx_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r[k] for k in cols})

    # --- sanity: no pair may straddle two splits
    seen = defaultdict(set)
    for r in out_rows:
        seen[r["pair_id"]].add(r["split"])
    straddle = [k for k, v in seen.items() if len(v) > 1]

    summary = defaultdict(lambda: {"real": 0, "manipulated": 0})
    for r in out_rows:
        summary[r["split"]]["manipulated" if r["label"] == 1 else "real"] += 1

    print("\nsplit                    real   manipulated")
    for k in ["train", "val", "test", "holdout_unseen_class", "holdout_clean_real"]:
        if k in summary:
            print(f"{k:24s} {summary[k]['real']:6d} {summary[k]['manipulated']:12d}")
    print(f"\ntotal images: {len(out_rows)}")
    print(f"pairs straddling splits: {len(straddle)}  (must be 0)")
    print(f"food classes with fakes: {len(manip_classes)} | real-only classes: {len(unseen_classes)}")
    print(f"\nwrote {idx_path}")

    with open(os.path.join(OUTDIR, "index_summary.json"), "w") as fh:
        json.dump(
            {
                "counts": {k: dict(v) for k, v in summary.items()},
                "total_images": len(out_rows),
                "pairs": len(rows),
                "straddling_pairs": len(straddle),
                "classes_with_fakes": len(manip_classes),
                "real_only_classes": len(unseen_classes),
            },
            fh,
            indent=2,
        )


if __name__ == "__main__":
    main()
