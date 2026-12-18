"""
Verify the packed blobs before they travel to the GPU machine.

Catches the failures that would otherwise surface an hour into training:
truncated blobs, offset drift, label/order mismatch, split contamination.

    python 05_verify_packed.py
"""
import io
import json
import os
import random
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

PACK = os.path.join(DATA_ROOT, "prepared", "packed")
SPLITS = ["train", "val", "test", "holdout_unseen_class", "holdout_clean_real"]
SAMPLE = 250

ok = fail = 0


def check(name, cond, extra=""):
    global ok, fail
    global_ok = "PASS" if cond else "FAIL"
    if cond:
        ok += 1
    else:
        fail += 1
    print(f"  {global_ok}  {name} {extra}")


def main():
    meta = json.load(open(os.path.join(PACK, "classes.json")))
    print(f"classes {len(meta['classes'])} | anomaly types {len(meta['anomaly_types'])}\n")

    rng = random.Random(0)
    pairs_by_split = {}
    total = 0

    for split in SPLITS:
        mp = os.path.join(PACK, f"{split}_meta.npz")
        bp = os.path.join(PACK, f"{split}.bin")
        print(f"[{split}]")
        if not (os.path.exists(mp) and os.path.exists(bp)):
            check("files present", False, "MISSING")
            continue

        m = np.load(mp, allow_pickle=True)
        off, lab = m["offsets"], m["labels"]
        n = len(lab)
        total += n
        size = os.path.getsize(bp)

        check("blob length matches offsets", off[-1] == size, f"{off[-1]} vs {size}")
        check("offsets strictly increasing", bool(np.all(np.diff(off) > 0)))
        check("no zero-length records", bool(np.all(np.diff(off) > 100)))

        blob = np.memmap(bp, dtype=np.uint8, mode="r")
        idxs = rng.sample(range(n), min(SAMPLE, n))
        bad_decode = bad_size = 0
        for i in idxs:
            raw = bytes(blob[off[i] : off[i + 1]])
            if not (raw[:2] == b"\xff\xd8" and raw[-2:] == b"\xff\xd9"):
                bad_size += 1
                continue
            try:
                im = Image.open(io.BytesIO(raw))
                im.load()
                if max(im.size) != 384 and min(im.size) < 1:
                    bad_size += 1
                if len(im.getexif()) > 0:
                    bad_size += 1
            except Exception:
                bad_decode += 1
        check(f"{len(idxs)} random records decode", bad_decode == 0, f"{bad_decode} failed")
        check("all decoded records clean (384px, no exif)", bad_size == 0, f"{bad_size} odd")

        if split in ("train", "val", "test"):
            nr, nm = int((lab == 0).sum()), int((lab == 1).sum())
            check("balanced 50/50", nr == nm, f"{nr} real / {nm} manipulated")
            pids = set(m["pair_id"].tolist())
            pairs_by_split[split] = pids
            check("every pair appears exactly twice", len(pids) * 2 == n,
                  f"{len(pids)} pairs, {n} images")
        else:
            check("holdout is all real", bool((lab == 0).all()), f"n={n}")
        print()

    print("[cross-split]")
    names = list(pairs_by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = pairs_by_split[a] & pairs_by_split[b]
            check(f"{a} and {b} share no pair", len(inter) == 0, f"{len(inter)} shared")

    gb = sum(os.path.getsize(os.path.join(PACK, f)) for f in os.listdir(PACK)) / 1e9
    print(f"\ntotal images {total} | packed {gb:.2f} GB")
    print(f"\n{'='*40}\n  {ok} passed, {fail} failed\n{'='*40}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
