"""
Fit the forensic score ranges to this dataset, and measure whether each signal
actually carries information.

The ELA / noise / FFT scores are squashed into 0..1 through hand-picked lo/hi
cutoffs. Guessed cutoffs saturate (everything reads 0.00 or 1.00), which makes
the analyst panel useless. Here we measure the raw ratios on real prepared
images and set the cutoffs from the observed distribution.

Also reports each signal's standalone AUC. That number is worth knowing: if a
signal sits at 0.50 it is noise, and claiming it contributes would be dishonest.

    python 04_calibrate_forensics.py
"""
import os
import sys
import json
import random

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

sys.path.insert(0, os.path.join(REPO, "backend"))
from pipeline import Preprocessor  # noqa: E402

PREP = os.path.join(DATA_ROOT, "prepared", "images")
OUT = os.path.join(REPO, "reports")
N_PER_CLASS = 700
SEED = 0


def raw_signals(pre, img):
    """The unsquashed ratios behind the three forensic scores."""
    import cv2
    import io as _io

    rgb = np.asarray(img).astype(np.float32)
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)

    buf = _io.BytesIO()
    img.save(buf, format="JPEG", quality=pre.ela_quality)
    buf.seek(0)
    re = np.asarray(Image.open(buf).convert("RGB")).astype(np.float32)
    ela = np.abs(rgb - re).max(axis=2)
    ela_ratio = float(np.percentile(ela, 99.9)) / max(float(ela.mean()), 1e-3)

    residual = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    k = 16
    h, w = residual.shape
    hh, ww = h // k * k, w // k * k
    if hh >= k and ww >= k:
        tiles = residual[:hh, :ww].reshape(hh // k, k, ww // k, k).transpose(0, 2, 1, 3)
        energy = tiles.reshape(-1, k * k).std(axis=1)
        spread = float(np.percentile(energy, 98) / max(np.median(energy), 1e-3))
    else:
        spread = 1.0

    f = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())))
    cy, cx = np.array(f.shape) // 2
    yy, xx = np.ogrid[: f.shape[0], : f.shape[1]]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = r.max()
    fft_ratio = float(f[r > 0.55 * rmax].mean()) / max(float(f[r < 0.12 * rmax].mean()), 1e-6) * 1000.0

    return ela_ratio, spread, fft_ratio


def main():
    pre = Preprocessor()
    rng = random.Random(SEED)
    rows, labels = [], []

    for label, sub in ((0, "real"), (1, "manipulated")):
        d = os.path.join(PREP, sub)
        fs = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
        rng.shuffle(fs)
        for i, f in enumerate(fs[:N_PER_CLASS]):
            try:
                with Image.open(os.path.join(d, f)) as im:
                    rows.append(raw_signals(pre, im.convert("RGB")))
                    labels.append(label)
            except Exception:
                continue
            if (i + 1) % 200 == 0:
                print(f"  {sub} {i+1}/{N_PER_CLASS}")

    X = np.array(rows)
    y = np.array(labels)
    names = ["ela", "noise", "fft"]
    print(f"\nmeasured {len(y)} images ({int((y==0).sum())} real / {int((y==1).sum())} manipulated)\n")

    cfg, report = {}, {}
    print(f"{'signal':8} {'lo(p05)':>10} {'hi(p95)':>10} {'real med':>10} {'manip med':>10} {'AUC':>7}")
    for i, nm in enumerate(names):
        v = X[:, i]
        finite = v[np.isfinite(v)]
        lo, hi = float(np.percentile(finite, 5)), float(np.percentile(finite, 95))
        if hi - lo < 1e-6:
            hi = lo + 1.0
        auc = float(roc_auc_score(y, v))
        # a signal can be informative in either direction; report the honest strength
        strength = max(auc, 1 - auc)
        cfg[nm] = {"lo": round(lo, 4), "hi": round(hi, 4)}
        report[nm] = {
            "lo": round(lo, 4), "hi": round(hi, 4),
            "real_median": round(float(np.median(v[y == 0])), 4),
            "manip_median": round(float(np.median(v[y == 1])), 4),
            "auc": round(auc, 4),
            "separation_strength": round(strength, 4),
            "informative": bool(strength > 0.55),
        }
        print(f"{nm:8} {lo:10.3f} {hi:10.3f} {np.median(v[y==0]):10.3f} "
              f"{np.median(v[y==1]):10.3f} {auc:7.4f}")

    # the three together, as a crude stacked check
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xc = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-9)
    combo = float(cross_val_score(LogisticRegression(max_iter=1000), Xc, y,
                                  cv=5, scoring="roc_auc").mean())
    print(f"\nall three combined (logistic, 5-fold): AUC {combo:.4f}")
    print("for reference, the CNN should land far above this - the forensic scores")
    print("are a secondary signal and an explanation aid, not the verdict.")

    os.makedirs(OUT, exist_ok=True)
    json.dump({"ranges": cfg, "detail": report, "combined_auc": round(combo, 4),
               "n_samples": int(len(y))},
              open(os.path.join(OUT, "forensic_ranges.json"), "w"), indent=2)
    print(f"\nwrote {os.path.join(OUT, 'forensic_ranges.json')}")


if __name__ == "__main__":
    main()
