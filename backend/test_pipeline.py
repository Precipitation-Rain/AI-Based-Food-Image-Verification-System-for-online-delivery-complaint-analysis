"""
End-to-end smoke test using a stand-in ONNX model.

Verifies the plumbing before the real weights exist: preprocessing determinism,
bundle building, calibration, inference, CAM overlay, pickling, and the HTTP
endpoints. Run it again after dropping in the real model.

    python test_pipeline.py
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

IMG = 384
CHANNELS = 32
FEAT = 12


def make_stub_onnx(path):
    """A tiny conv net with the same output contract as the real export:
    (logit, feature_map). Untrained - only the shapes and wiring are under test."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.RandomState(0)
    w1 = rng.randn(CHANNELS, 3, 3, 3).astype(np.float32) * 0.05
    wcam = (rng.randn(1, CHANNELS).astype(np.float32) * 0.1)
    bcam = np.zeros(1, np.float32)

    init = [
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(wcam.reshape(1, CHANNELS, 1, 1), "wcam"),
        numpy_helper.from_array(bcam, "bcam"),
    ]
    stride = IMG // FEAT
    nodes = [
        helper.make_node("Conv", ["input", "w1"], ["c1"], kernel_shape=[3, 3],
                         strides=[stride, stride], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["features"]),
        helper.make_node("GlobalAveragePool", ["features"], ["pooled"]),
        helper.make_node("Conv", ["pooled", "wcam", "bcam"], ["lg4"], kernel_shape=[1, 1]),
        helper.make_node("Flatten", ["lg4"], ["logit"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "stub",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["b", 3, IMG, IMG])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["b", 1]),
         helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                       ["b", CHANNELS, "fh", "fw"])],
        initializer=init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return wcam


def sample_image(seed=0, size=(640, 480)):
    rng = np.random.RandomState(seed)
    a = np.zeros((size[1], size[0], 3), np.uint8)
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    a[..., 0] = (140 + 60 * np.sin(xx / 40.0)).astype(np.uint8)
    a[..., 1] = (110 + 40 * np.cos(yy / 35.0)).astype(np.uint8)
    a[..., 2] = 90
    a = np.clip(a.astype(int) + rng.randint(-12, 12, a.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=78)
    return buf.getvalue()


def main():
    ok, fail = 0, 0

    def check(name, cond, extra=""):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"  PASS  {name} {extra}")
        else:
            fail += 1
            print(f"  FAIL  {name} {extra}")

    tmp = tempfile.mkdtemp(prefix="ff_test_")
    src = os.path.join(tmp, "gpu_outputs")
    os.makedirs(src)
    print(f"scratch: {tmp}\n")

    # ---------------------------------------------------------------- stub model
    print("[1] building stub ONNX")
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("  installing onnx ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=True)
    wcam = make_stub_onnx(os.path.join(src, "model.onnx"))
    np.savez(os.path.join(src, "cam_weights.npz"), W=wcam, b=np.zeros(1, np.float32))
    check("stub onnx written", os.path.exists(os.path.join(src, "model.onnx")))

    json.dump(
        {"backbone": "stub", "img_size": IMG, "threshold": 0.0,
         "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
         "letterbox_fill": [114, 114, 114],
         "canonical": {"long_side": 384, "jpeg_quality": 90, "subsampling": "4:2:0"}},
        open(os.path.join(src, "model_config.json"), "w"),
    )
    rng = np.random.RandomState(1)
    n = 3000
    y = (rng.rand(n) > 0.5).astype(np.int64)
    lg = rng.randn(n) * 1.5 + y * 3.0          # overconfident-looking separation
    np.savez(os.path.join(src, "val_test_logits.npz"), threshold=0.0,
             val_logits=lg, val_y=y, test_logits=lg, test_y=y)
    json.dump({"results": {"test": {"accuracy": 0.91}}}, open(os.path.join(src, "metrics.json"), "w"))

    # ---------------------------------------------------------------- preprocessor
    print("\n[2] preprocessor")
    from pipeline import Calibrator, FoodPipeline, Preprocessor, PipelineError

    pre = Preprocessor()
    img_bytes = sample_image()
    out1 = pre.run(img_bytes)
    out2 = pre.run(img_bytes)
    check("tensor shape", out1["tensor"].shape == (1, 3, IMG, IMG), str(out1["tensor"].shape))
    check("deterministic", np.array_equal(out1["tensor"], out2["tensor"]))
    check("canonical long side == 384", max(out1["canonical"].size) == 384,
          str(out1["canonical"].size))

    canon = out1["canonical"]
    check("canonicalize is idempotent",
          np.abs(np.asarray(pre.canonicalize(canon), np.int16)
                 - np.asarray(canon, np.int16)).max() <= 2)
    buf = io.BytesIO()
    canon.save(buf, "JPEG", quality=90, subsampling=2)
    check("canonical output carries no EXIF", len(Image.open(io.BytesIO(buf.getvalue())).getexif()) == 0)

    f = out1["forensic"]
    check("forensic keys", {"ela", "noise", "fft"} <= set(f), str(sorted(f)))
    check("forensic in range", all(0.0 <= f[k] <= 1.0 for k in ("ela", "noise", "fft")),
          str({k: f[k] for k in ("ela", "noise", "fft")}))
    check("denoise stage runs", pre.denoise(canon).size == canon.size)
    check("enhance stage runs", pre.enhance(canon).size == canon.size)

    try:
        pre.run(b"this is not an image")
        check("rejects garbage input", False)
    except PipelineError:
        check("rejects garbage input", True)

    # portrait / tiny / png must all survive
    for name, blob in [
        ("portrait", sample_image(2, (400, 900))),
        ("tiny", sample_image(3, (48, 32))),
    ]:
        try:
            t = pre.run(blob)["tensor"]
            check(f"handles {name}", t.shape == (1, 3, IMG, IMG))
        except Exception as e:
            check(f"handles {name}", False, str(e)[:60])

    png = io.BytesIO()
    Image.open(io.BytesIO(sample_image(4))).save(png, "PNG")
    check("handles png", pre.run(png.getvalue())["tensor"].shape == (1, 3, IMG, IMG))

    # ---------------------------------------------------------------- calibration
    print("\n[3] calibration")
    cal = Calibrator.fit(lg, y, 0.0)
    check("temperature fitted", cal.fitted and 0.25 <= cal.temperature <= 6.0,
          f"T={cal.temperature:.3f}")
    p_hi, p_lo = cal.probability(6.0), cal.probability(-6.0)
    check("monotonic", p_hi > 0.5 > p_lo, f"{p_lo:.3f} .. {p_hi:.3f}")

    # ---------------------------------------------------------------- bundle
    print("\n[4] build_bundle")
    bundle = os.path.join(tmp, "food_forensics_v1")
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "build_bundle.py"), "--from", src, "--out", bundle],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
    check("build_bundle exits 0", r.returncode == 0)
    for f_ in ["model.onnx", "manifest.json", "preprocessor.joblib",
               "calibrator.joblib", "pipeline.pkl", "pipeline.py", "cam_weights.npz"]:
        check(f"bundle has {f_}", os.path.exists(os.path.join(bundle, f_)))

    # ---------------------------------------------------------------- inference
    print("\n[5] inference")
    pipe = FoodPipeline.load(bundle)
    res = pipe.predict(img_bytes)
    check("verdict valid", res["verdict"] in {"AUTHENTIC", "MANIPULATED", "UNCERTAIN"},
          res["verdict"])
    check("confidence in 0..1", 0.0 <= res["confidence"] <= 1.0, f"{res['confidence']:.3f}")
    check("probability in 0..1", 0.0 <= res["manipulation_probability"] <= 1.0)
    check("action present", res["action"] in
          {"approve_refund", "reject_refund", "manual_review"}, res["action"])
    check("forensic block returned", "forensic" in res)
    check("heatmap is a png data uri", res.get("heatmap", "").startswith("data:image/png;base64,"),
          f"{len(res.get('heatmap',''))} chars")
    check("latency reported", res["time_ms"] > 0, f"{res['time_ms']} ms")

    # confidence must be reported against the stated verdict, not always P(manipulated)
    consistent = (
        abs(res["confidence"] - res["manipulation_probability"]) < 1e-6
        if res["verdict"] == "MANIPULATED"
        else abs(res["confidence"] - (1 - res["manipulation_probability"])) < 1e-6
    )
    check("confidence matches verdict", consistent or res["verdict"] == "UNCERTAIN")

    same = pipe.predict(img_bytes)
    check("repeatable", abs(same["manipulation_probability"] - res["manipulation_probability"]) < 1e-9)

    z1 = pipe.predict(img_bytes, heatmap=False)
    check("heatmap can be skipped", "heatmap" not in z1)

    # three-zone routing
    for prob, want in [(0.99, "MANIPULATED"), (0.05, "AUTHENTIC"), (0.6, "UNCERTAIN")]:
        check(f"zone {prob} -> {want}", pipe._decide(prob)[0] == want)

    # ---------------------------------------------------------------- pickling
    print("\n[6] pickle round-trip")
    import joblib

    p2 = joblib.load(os.path.join(bundle, "pipeline.pkl"))
    r2 = p2.predict(img_bytes)
    check("pickled pipeline predicts",
          abs(r2["manipulation_probability"] - res["manipulation_probability"]) < 1e-9)
    check("info() works", "version" in p2.info())

    # ---------------------------------------------------------------- api
    print("\n[7] FastAPI endpoints")
    try:
        from fastapi.testclient import TestClient

        os.environ["MODEL_BUNDLE"] = bundle
        sys.modules.pop("main", None)
        import main as backend

        with TestClient(backend.app) as client:
            h = client.get("/health").json()
            check("/health ok", h["status"] == "ok", str(h))
            check("/info ok", client.get("/info").status_code == 200)

            rp = client.post("/predict", files={"file": ("a.jpg", img_bytes, "image/jpeg")})
            check("/predict 200", rp.status_code == 200, str(rp.status_code))
            body = rp.json()
            check("/predict returns verdict", "verdict" in body and "case_id" in body)
            check("/predict returns heatmap", body.get("heatmap", "").startswith("data:image"))

            bad = client.post("/predict", files={"file": ("a.txt", b"nope", "text/plain")})
            check("/predict rejects non-image", bad.status_code == 415, str(bad.status_code))

            empty = client.post("/predict", files={"file": ("a.jpg", b"", "image/jpeg")})
            check("/predict rejects empty", empty.status_code == 400, str(empty.status_code))

            corrupt = client.post("/predict", files={"file": ("a.jpg", b"\xff\xd8notjpeg", "image/jpeg")})
            check("/predict rejects corrupt", corrupt.status_code == 400, str(corrupt.status_code))

            bt = client.post("/predict/batch", files=[
                ("files", ("a.jpg", img_bytes, "image/jpeg")),
                ("files", ("b.jpg", sample_image(5), "image/jpeg")),
            ])
            check("/predict/batch 200", bt.status_code == 200)
            check("/predict/batch count", bt.json()["count"] == 2)

            cs = client.get("/cases").json()
            check("/cases records", cs["total"] >= 3, f"total={cs['total']}")
            check("/cases hides heatmap", all("heatmap" not in c for c in cs["cases"]))
            ex = client.get("/cases/export")
            check("/cases/export csv", ex.status_code == 200 and "case_id" in ex.text)
    except Exception as e:
        import traceback

        traceback.print_exc()
        check("api suite", False, str(e)[:80])

    print(f"\n{'='*46}\n  {ok} passed, {fail} failed\n{'='*46}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
