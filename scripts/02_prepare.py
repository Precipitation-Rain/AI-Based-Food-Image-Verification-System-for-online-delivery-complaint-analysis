"""
Step 3 - clean, resize, and re-encode every image IDENTICALLY.

This is the step that kills the leak. Real and manipulated images currently
carry different JPEG quantisation tables and different EXIF presence, which
lets a model separate them without looking at a single pixel.

Fix: decode every image to raw pixels, throw the original container away, and
re-encode all of them through the exact same path:
    strip EXIF -> apply orientation -> RGB -> resize longest side to 384
    -> save JPEG quality 90, 4:2:0, no metadata

Afterwards every file on disk has the same header regardless of class, so the
only remaining difference is the pasted anomaly. The same function is reused
at inference time in the backend, so training and production see identical input.

Bounding boxes are rescaled to match the resized image.

Writes:  <FOOD_DATA_ROOT>/prepared/images/{real,manipulated}/*.jpg
         <FOOD_DATA_ROOT>/prepared/index_prepared.csv
"""
import os
import csv
import io
import sys
import time
from multiprocessing import Pool, cpu_count

from PIL import Image, ImageOps

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

ROOT = os.path.join(DATA_ROOT, "Capstone Dataset")
PREP = os.path.join(DATA_ROOT, "prepared")
IMG_OUT = os.path.join(PREP, "images")

TARGET_LONG_SIDE = 384
JPEG_QUALITY = 90
JPEG_SUBSAMPLING = 2  # 4:2:0, fixed for every image


def canonicalize(img: Image.Image, target_long_side: int = TARGET_LONG_SIDE):
    """The single source of truth for image normalisation.

    Used here for the training data and again inside the backend preprocessor,
    so an uploaded photo travels the exact same path the model was trained on.
    Returns (pil_image, scale_factor).
    """
    img = ImageOps.exif_transpose(img)      # honour rotation, then drop EXIF
    img = img.convert("RGB")
    w, h = img.size
    scale = target_long_side / float(max(w, h))
    if scale < 1.0:
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        img = img.resize((nw, nh), Image.LANCZOS)
    else:
        scale = 1.0
    return img, scale


def encode_canonical(img: Image.Image) -> bytes:
    """Re-encode through one fixed JPEG path. No EXIF, no ICC, no thumbnails."""
    # rebuild from raw bytes: drops info dict (exif/icc/thumbnail) at C speed
    clean = Image.frombytes("RGB", img.size, img.tobytes())
    buf = io.BytesIO()
    clean.save(
        buf,
        format="JPEG",
        quality=JPEG_QUALITY,
        subsampling=JPEG_SUBSAMPLING,
        optimize=False,
        progressive=False,
    )
    return buf.getvalue()


def safe_name(pair_id: str) -> str:
    return pair_id.replace("/", "__").replace("\\", "__")


def work(row):
    src = os.path.join(ROOT, row["path"].replace("/", os.sep))
    label_dir = "manipulated" if row["label"] == "1" else "real"
    name = safe_name(row["pair_id"]) + ".jpg"
    dst = os.path.join(IMG_OUT, label_dir, name)

    try:
        with Image.open(src) as im:
            img, scale = canonicalize(im)
            data = encode_canonical(img)
            w, h = img.size
    except Exception as e:
        return ("ERR", row["path"], str(e)[:120])

    with open(dst, "wb") as fh:
        fh.write(data)

    def sc(v):
        v = int(v)
        return -1 if v < 0 else max(0, round(v * scale))

    return (
        "OK",
        {
            "file": f"{label_dir}/{name}",
            "label": row["label"],
            "split": row["split"],
            "food_class": row["food_class"],
            "pair_id": row["pair_id"],
            "anomaly_type": row["anomaly_type"],
            "width": w,
            "height": h,
            "bbox_x": sc(row["bbox_x"]),
            "bbox_y": sc(row["bbox_y"]),
            "bbox_w": sc(row["bbox_w"]),
            "bbox_h": sc(row["bbox_h"]),
        },
    )


def main():
    for d in ("real", "manipulated"):
        os.makedirs(os.path.join(IMG_OUT, d), exist_ok=True)

    with open(os.path.join(PREP, "index.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"preparing {len(rows)} images -> {IMG_OUT}")
    print(f"canonical form: long side {TARGET_LONG_SIDE}px, JPEG q{JPEG_QUALITY}, 4:2:0, no metadata")

    n_workers = max(1, min(cpu_count() - 2, 10))
    out, errors = [], []
    t0 = time.time()

    with Pool(n_workers) as pool:
        for i, res in enumerate(pool.imap_unordered(work, rows, chunksize=64), 1):
            if res[0] == "OK":
                out.append(res[1])
            else:
                errors.append(res[1:])
            if i % 5000 == 0:
                el = time.time() - t0
                rate = i / el
                print(f"  {i}/{len(rows)}  {rate:.0f} img/s  eta {(len(rows)-i)/rate/60:.1f} min")

    cols = ["file", "label", "split", "food_class", "pair_id", "anomaly_type",
            "width", "height", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    outp = os.path.join(PREP, "index_prepared.csv")
    with open(outp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        out.sort(key=lambda r: (r["split"], r["label"], r["file"]))
        w.writerows(out)

    dt = time.time() - t0
    print(f"\ndone in {dt/60:.1f} min | written {len(out)} | failed {len(errors)}")
    for e in errors[:10]:
        print("  ERR", e)
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
