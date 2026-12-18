"""
Step 3b - pack the prepared images into a few large binary blobs.

Reading 100,000 small JPEG files is what makes Colab/Drive crawl. Instead we
concatenate the JPEG bytes of each split into one blob file plus a small
metadata array of offsets. The training Dataset memory-maps the blob and slices
out the bytes it needs - no per-file open, no extraction step, no extra library.

Also drops any pair whose twin failed to prepare, so the real/manipulated
balance stays exactly 50/50 and no image is left without its partner.

Writes: <FOOD_DATA_ROOT>/prepared/packed/{split}.bin  +  {split}_meta.npz
        <FOOD_DATA_ROOT>/prepared/packed/classes.json
"""
import os
import csv
import json
import numpy as np
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

PREP = os.path.join(DATA_ROOT, "prepared")
IMG = os.path.join(PREP, "images")
OUT = os.path.join(PREP, "packed")

PAIRED_SPLITS = {"train", "val", "test"}


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(PREP, "index_prepared.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"loaded {len(rows)} prepared rows")

    # --- drop orphans: in paired splits every pair_id must have both labels
    seen = defaultdict(set)
    for r in rows:
        if r["split"] in PAIRED_SPLITS:
            seen[r["pair_id"]].add(r["label"])
    orphans = {k for k, v in seen.items() if v != {"0", "1"}}
    if orphans:
        print(f"dropping {len(orphans)} incomplete pair(s): {sorted(orphans)[:5]}")
    rows = [r for r in rows if not (r["split"] in PAIRED_SPLITS and r["pair_id"] in orphans)]

    classes = sorted({r["food_class"] for r in rows})
    cls_id = {c: i for i, c in enumerate(classes)}
    anoms = sorted({r["anomaly_type"] for r in rows})
    anom_id = {a: i for i, a in enumerate(anoms)}

    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)

    summary = {}
    for split, items in by_split.items():
        items.sort(key=lambda r: r["file"])
        blob_path = os.path.join(OUT, f"{split}.bin")
        offsets = np.zeros(len(items) + 1, dtype=np.int64)
        labels = np.zeros(len(items), dtype=np.int8)
        food = np.zeros(len(items), dtype=np.int16)
        anom = np.zeros(len(items), dtype=np.int16)
        bbox = np.zeros((len(items), 4), dtype=np.int32)
        wh = np.zeros((len(items), 2), dtype=np.int32)
        pair_ids = []

        pos = 0
        with open(blob_path, "wb") as blob:
            for i, r in enumerate(items):
                with open(os.path.join(IMG, r["file"].replace("/", os.sep)), "rb") as fh:
                    data = fh.read()
                blob.write(data)
                offsets[i] = pos
                pos += len(data)
                labels[i] = int(r["label"])
                food[i] = cls_id[r["food_class"]]
                anom[i] = anom_id[r["anomaly_type"]]
                bbox[i] = [int(r["bbox_x"]), int(r["bbox_y"]),
                           int(r["bbox_w"]), int(r["bbox_h"])]
                wh[i] = [int(r["width"]), int(r["height"])]
                pair_ids.append(r["pair_id"])
        offsets[len(items)] = pos

        np.savez_compressed(
            os.path.join(OUT, f"{split}_meta.npz"),
            offsets=offsets, labels=labels, food_class=food,
            anomaly=anom, bbox=bbox, size=wh,
            pair_id=np.array(pair_ids, dtype=object),
        )
        mb = pos / 1e6
        n_real = int((labels == 0).sum())
        n_man = int((labels == 1).sum())
        summary[split] = {"n": len(items), "real": n_real, "manipulated": n_man,
                          "blob_mb": round(mb, 1)}
        print(f"{split:24s} n={len(items):6d}  real={n_real:6d}  manip={n_man:6d}  {mb:8.1f} MB")

    meta = {
        "classes": classes,
        "anomaly_types": anoms,
        "splits": summary,
        "canonical": {"long_side": 384, "jpeg_quality": 90, "subsampling": "4:2:0",
                      "metadata": "stripped"},
    }
    with open(os.path.join(OUT, "classes.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    total = sum(v["blob_mb"] for v in summary.values())
    print(f"\ntotal packed size: {total/1000:.2f} GB -> {OUT}")


if __name__ == "__main__":
    main()
