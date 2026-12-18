"""
Assembles the deployable bundle from the notebook's outputs.

    python build_bundle.py --from ../gpu_outputs --out food_forensics_v1

Expects in --from:
    model.onnx  model_config.json  cam_weights.npz  val_test_logits.npz  metrics.json

Produces:
    food_forensics_v1/
        model.onnx           the network
        cam_weights.npz      classifier weights for the heatmap
        preprocessor.joblib  the cleaning stages
        calibrator.joblib    temperature scaling
        manifest.json        everything needed to rebuild the pipeline
        pipeline.py          the class itself, so the bundle is self-contained
        pipeline.pkl         picklable wrapper (loads the bundle above)
        metrics.json         the honest numbers from training

The calibration step is the reason this is a script and not a copy: the raw
network is overconfident, and fitting one temperature on the validation logits
is what makes a reported 94% behave like 94%.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import BUNDLE_VERSION, Calibrator, FoodPipeline, Preprocessor  # noqa: E402


def reliability(logits, labels, cal, bins=10):
    """How far the stated confidence sits from observed frequency (lower is better)."""
    p = np.array([cal.probability(float(x)) for x in logits])
    y = labels.astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1.0)
        if m.sum() == 0:
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        rows.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": int(m.sum()),
                     "stated": round(conf, 3), "observed": round(acc, 3)})
    return float(ece), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="folder with the notebook outputs")
    ap.add_argument("--out", dest="out", default="food_forensics_v1")
    ap.add_argument("--review-low", type=float, default=0.40)
    ap.add_argument("--review-high", type=float, default=0.90)
    args = ap.parse_args()

    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    need = ["model.onnx", "model_config.json", "val_test_logits.npz"]
    missing = [f for f in need if not os.path.exists(os.path.join(src, f))]
    if missing:
        sys.exit(f"missing from {src}: {missing}")
    os.makedirs(out, exist_ok=True)

    cfg = json.load(open(os.path.join(src, "model_config.json")))
    z = np.load(os.path.join(src, "val_test_logits.npz"), allow_pickle=True)
    thr = float(z["threshold"]) if "threshold" in z else float(cfg.get("threshold", 0.0))

    # ---- calibrate on validation only
    cal = Calibrator.fit(z["val_logits"], z["val_y"], thr)
    ece_before, _ = reliability(z["val_logits"], z["val_y"],
                                Calibrator(temperature=1.0, bias=thr, threshold=thr))
    ece_after, table = reliability(z["val_logits"], z["val_y"], cal)
    print(f"temperature {cal.temperature:.3f} | threshold {thr:.4f}")
    print(f"calibration error  before {ece_before:.4f} -> after {ece_after:.4f}")
    print(f"{'range':>12} {'n':>7} {'stated':>8} {'observed':>9}")
    for r in table:
        print(f"{r['bin']:>12} {r['n']:7d} {r['stated']:8.3f} {r['observed']:9.3f}")

    if "test_logits" in z:
        p = np.array([cal.probability(float(x)) for x in z["test_logits"]])
        yt = z["test_y"].astype(float)
        acc = float(((p >= 0.5) == (yt == 1)).mean())
        auto = (p >= args.review_high) | (p <= args.review_low)
        auto_acc = float(((p[auto] >= 0.5) == (yt[auto] == 1)).mean()) if auto.sum() else float("nan")
        print(f"\ntest accuracy {acc:.4f}")
        print(f"auto-decided {auto.mean()*100:.1f}% of cases at {auto_acc:.4f} accuracy; "
              f"the rest go to manual review")

    pre = Preprocessor(
        long_side=cfg["canonical"]["long_side"],
        jpeg_quality=cfg["canonical"]["jpeg_quality"],
        img_size=cfg["img_size"],
        mean=tuple(cfg["mean"]),
        std=tuple(cfg["std"]),
        letterbox_fill=tuple(cfg.get("letterbox_fill", [114, 114, 114])),
    )

    # model.onnx.data holds the weights when torch exports with external data;
    # without it the graph loads but every tensor is empty
    for f in ["model.onnx", "model.onnx.data", "cam_weights.npz", "metrics.json"]:
        s = os.path.join(src, f)
        if not os.path.exists(s):
            continue
        try:
            shutil.copy2(s, os.path.join(out, f))
        except OSError as e:
            # onnxruntime memory-maps the weights, so a running server locks them on Windows
            sys.exit(os.linesep.join([
                "",
                f"cannot overwrite {f}: {e}",
                "A server is probably still using this bundle. Stop it first:",
                "  Get-NetTCPConnection -LocalPort 8000 -State Listen |"
                " ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }",
                "then run this command again.",
            ]))
    shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py"),
                 os.path.join(out, "pipeline.py"))

    metrics = {}
    mp = os.path.join(src, "metrics.json")
    if os.path.exists(mp):
        metrics = json.load(open(mp)).get("results", {})

    manifest = {
        "version": BUNDLE_VERSION,
        "backbone": cfg.get("backbone"),
        "preprocessor": {
            "long_side": pre.long_side, "jpeg_quality": pre.jpeg_quality,
            "subsampling": pre.subsampling, "img_size": pre.img_size,
            "mean": list(pre.mean), "std": list(pre.std),
            "letterbox_fill": list(pre.letterbox_fill), "ela_quality": pre.ela_quality,
            "version": BUNDLE_VERSION,
        },
        "calibrator": {"temperature": cal.temperature, "bias": cal.bias,
                       "threshold": cal.threshold, "fitted": True},
        "review_low": args.review_low,
        "review_high": args.review_high,
        "calibration_error": {"before": round(ece_before, 4), "after": round(ece_after, 4)},
        "metrics": metrics,
    }
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)

    import joblib

    joblib.dump(pre, os.path.join(out, "preprocessor.joblib"))
    joblib.dump(cal, os.path.join(out, "calibrator.joblib"))

    pipe = FoodPipeline(preprocessor=pre, calibrator=cal, config=manifest, bundle_dir=out,
                        review_low=args.review_low, review_high=args.review_high)
    joblib.dump(pipe, os.path.join(out, "pipeline.pkl"))

    print(f"\nbundle written to {out}")
    for f in sorted(os.listdir(out)):
        print(f"  {f:24s} {os.path.getsize(os.path.join(out, f))/1e6:8.2f} MB")


if __name__ == "__main__":
    main()
