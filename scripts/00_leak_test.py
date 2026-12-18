"""
Leak test: can we tell REAL from MANIPULATED using ONLY the JPEG container,
without ever decoding a single pixel?

Features used (all read from the file header):
  - JPEG quantization tables (the compression settings baked in on save)
  - whether EXIF camera metadata is present, and how many tags
  - file size and image dimensions

If a model scores near 100% here, the dataset is separable by re-encoding
artefacts alone and ANY pixel model trained on it is learning the wrong thing.

Run twice: once on the raw dataset, once on the prepared dataset.
    python 00_leak_test.py raw
    python 00_leak_test.py prepared
"""
import os
import sys
import json
import random
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

ROOT = os.path.join(DATA_ROOT, "Capstone Dataset")
OUT = os.path.join(REPO, "reports")
PER_CLASS = 6000
SEED = 0


def container_features(path):
    """Everything obtainable without decoding pixels."""
    try:
        im = Image.open(path)  # lazy: header only
        w, h = im.size
        q = im.quantization
        exif = im.getexif()
        feats = []
        for tbl in (0, 1):
            vals = list(q.get(tbl, [0] * 64))[:64]
            feats.extend(vals + [0] * (64 - len(vals)))
        feats.append(len(exif))
        feats.append(1.0 if len(exif) > 0 else 0.0)
        feats.append(os.path.getsize(path))
        feats.extend([w, h, w / max(h, 1)])
        return feats
    except Exception:
        return None


def collect(mode):
    rng = random.Random(SEED)
    real, manip = [], []

    if mode == "raw":
        manip_root = os.path.join(ROOT, "Manipulated")
        real_root = os.path.join(ROOT, "Real", "train")
        classes = sorted(os.listdir(manip_root))
        for c in classes:
            d = os.path.join(manip_root, c)
            fs = [f for f in os.listdir(d) if f.lower().endswith(".jpg")]
            rng.shuffle(fs)
            manip += [os.path.join(d, f) for f in fs[: PER_CLASS // len(classes) + 2]]
            rd = os.path.join(real_root, c)
            if os.path.isdir(rd):
                rf = [f for f in os.listdir(rd) if f.lower().endswith(".jpg")]
                rng.shuffle(rf)
                real += [os.path.join(rd, f) for f in rf[: PER_CLASS // len(classes) + 2]]
    else:
        prep = os.path.join(DATA_ROOT, "prepared", "images")
        for lbl, bucket in (("real", real), ("manipulated", manip)):
            d = os.path.join(prep, lbl)
            if not os.path.isdir(d):
                sys.exit(f"missing {d} - run 02_prepare.py first")
            fs = [f for f in os.listdir(d) if f.lower().endswith(".jpg")]
            rng.shuffle(fs)
            bucket += [os.path.join(d, f) for f in fs[:PER_CLASS]]

    return real[:PER_CLASS], manip[:PER_CLASS]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "raw"
    real, manip = collect(mode)
    print(f"[{mode}] sampled {len(real)} real / {len(manip)} manipulated")

    X, y = [], []
    for paths, label in ((real, 0), (manip, 1)):
        for p in paths:
            f = container_features(p)
            if f is not None:
                X.append(f)
                y.append(label)
    X = np.array(X, dtype=np.float64)
    y = np.array(y)
    print(f"[{mode}] feature matrix {X.shape}")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    prob = clf.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, pred)
    auc = roc_auc_score(yte, prob)

    # single most damning feature: does EXIF presence alone separate the classes?
    exif_col = 128
    exif_real = X[y == 0][:, exif_col + 1].mean()
    exif_manip = X[y == 1][:, exif_col + 1].mean()

    # do the quantization tables overlap at all between classes?
    qt_real = {tuple(r[:64]) for r in X[y == 0]}
    qt_manip = {tuple(r[:64]) for r in X[y == 1]}
    overlap = len(qt_real & qt_manip)

    res = {
        "mode": mode,
        "n_samples": int(len(y)),
        "header_only_accuracy": round(float(acc), 4),
        "header_only_auc": round(float(auc), 4),
        "pct_real_with_exif": round(float(exif_real) * 100, 2),
        "pct_manipulated_with_exif": round(float(exif_manip) * 100, 2),
        "distinct_qtables_real": len(qt_real),
        "distinct_qtables_manipulated": len(qt_manip),
        "qtables_shared_between_classes": overlap,
    }
    print(json.dumps(res, indent=2))

    verdict = (
        "LEAK PRESENT - dataset is separable without looking at pixels"
        if acc > 0.65
        else "CLEAN - header carries no usable class signal"
    )
    res["verdict"] = verdict
    print("\n>>", verdict)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"leak_{mode}.json"), "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
