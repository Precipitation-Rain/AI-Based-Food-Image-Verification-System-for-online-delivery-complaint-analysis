"""Generates train.ipynb from plain cell sources (avoids hand-writing JSON)."""
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("FOOD_DATA_ROOT", os.path.join(REPO, "data"))  # holds the raw and prepared images

OUT = os.path.join(REPO, "notebooks", "train.ipynb")

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.splitlines(True)}

cells = []

cells.append(md(r"""# Food Image Manipulation Detector — Training

Detects whether a food photo has had a foreign object (hair, dirt, insect, plastic,
metal, glass) pasted into it.

## Before you run

1. Copy the `packed/` folder next to this notebook (or set `DATA` below to its path).
   Expected files: `train.bin`, `train_meta.npz`, `val.bin`, `val_meta.npz`,
   `test.bin`, `test_meta.npz`, `holdout_*.bin/_meta.npz`, `classes.json`.
2. Make sure a GPU is visible — cell 2 prints it. On CPU this will take days.
3. Run all cells top to bottom. Roughly 2–4 hours on a single modern GPU.

## What it produces

| file | purpose |
|---|---|
| `model_best.pt` | trained weights |
| `model.onnx` | the file the backend actually loads |
| `val_test_logits.npz` | raw scores, used to calibrate the confidence |
| `metrics.json` | honest accuracy on every test set |

**Send all four back.** They plug straight into the FastAPI backend.

## Two things that make this model honest

**The dataset was leaking.** Real and manipulated images had different JPEG
quantisation tables and different EXIF presence, so a classifier could hit 100%
by reading file headers without decoding a pixel. Every image has now been
re-encoded through one identical path — that leak measured 100% before, 50.9% after.

**Real fakes won't come from this one tool.** The dataset only contains six
anomaly types made by one pasting script. Training on those alone produces a
model that recognises *those six objects*. So we also paste random synthetic
patches during training, which forces the model to learn *"something was
composited here"* rather than *"that looks like a hair"*."""))

cells.append(code(r"""import os, sys, json, time, math, io, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFilter

try:
    import timm
except ImportError:
    !pip -q install timm
    import timm

DATA   = "packed"          # folder holding the .bin / _meta.npz files
OUTDIR = "."
IMG    = 384               # model input size
BATCH  = 24                # lower to 16 if you hit out-of-memory
EPOCHS = 10
LR     = 2e-4
WD     = 1e-4
SPLICE_P = 0.25            # chance a real training image gets a synthetic paste
SEED   = 42
BACKBONE = "tf_efficientnetv2_s.in21k_ft_in1k"
WORKERS = 4 if os.name != "nt" else 0

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| device:", dev)
if dev == "cuda":
    print(torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("WARNING: no GPU found. This will be extremely slow.")
print(json.load(open(os.path.join(DATA, "classes.json")))["splits"])"""))

cells.append(md(r"""## Dataset

The images live as raw JPEG bytes concatenated into one blob per split, with an
offsets array alongside. We memory-map the blob and slice out the bytes we need —
no per-file open, which is what makes this fast on Colab/Kaggle."""))

cells.append(code(r'''MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)


def letterbox(img, size=IMG):
    """Pad to square instead of cropping — a cropped-out hair would become a wrong label."""
    w, h = img.size
    s = size / max(w, h)
    if s != 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
    return canvas


class BlobSet(Dataset):
    def __init__(self, data_dir, split, train=False, splice_p=0.0):
        m = np.load(os.path.join(data_dir, f"{split}_meta.npz"), allow_pickle=True)
        self.off = m["offsets"]; self.labels = m["labels"].astype(np.float32)
        self.bbox = m["bbox"]
        self.path = os.path.join(data_dir, f"{split}.bin")
        self.blob = None
        self.train = train
        self.splice_p = splice_p
        self.n = len(self.labels)

    def __len__(self):
        return self.n

    def _raw(self, i):
        if self.blob is None:                      # opened lazily, per worker
            self.blob = np.memmap(self.path, dtype=np.uint8, mode="r")
        return bytes(self.blob[self.off[i]:self.off[i + 1]])

    def _img(self, i):
        return Image.open(io.BytesIO(self._raw(i))).convert("RGB")

    def __getitem__(self, i):
        img = self._img(i)
        y = float(self.labels[i])

        if self.train:
            # ---- synthetic splice: teaches "something was pasted", not "that's a hair"
            if y == 0.0 and random.random() < self.splice_p:
                img = synth_splice(img, self._img(random.randrange(self.n)))
                y = 1.0

            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.15:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)

            # ---- robustness to how real complaint photos actually arrive
            if random.random() < 0.6:                       # re-compression
                b = io.BytesIO()
                img.save(b, "JPEG", quality=random.randint(45, 95))
                img = Image.open(b).convert("RGB")
            if random.random() < 0.3:                       # downscale/upscale
                w, h = img.size
                f = random.uniform(0.5, 0.85)
                img = img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR)
                img = img.resize((w, h), Image.BILINEAR)
            if random.random() < 0.2:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9)))

        img = letterbox(img)
        a = np.asarray(img, np.float32) / 255.0

        if self.train:
            if random.random() < 0.5:                       # brightness / contrast
                a = np.clip(a * random.uniform(0.85, 1.15) + random.uniform(-0.06, 0.06), 0, 1)
            if random.random() < 0.25:                       # sensor-ish noise
                a = np.clip(a + np.random.normal(0, random.uniform(0.004, 0.015), a.shape), 0, 1)

        a = (a - MEAN) / STD
        return torch.from_numpy(a.transpose(2, 0, 1).copy()), torch.tensor(y)


def synth_splice(base, donor):
    """Paste a random soft-edged patch from another photo into this one.

    Deliberately varied in size, shape, colour and blending so the model cannot
    latch onto one particular kind of paste.
    """
    base = base.copy()
    W, H = base.size
    side = random.randint(max(10, int(min(W, H) * 0.05)), max(14, int(min(W, H) * 0.28)))
    donor = donor.resize((max(W, side * 2), max(H, side * 2)), Image.BILINEAR)
    dx = random.randrange(0, max(1, donor.size[0] - side))
    dy = random.randrange(0, max(1, donor.size[1] - side))
    patch = donor.crop((dx, dy, dx + side, dy + side))

    if random.random() < 0.6:                                # colour mismatch
        arr = np.asarray(patch, np.float32)
        arr = arr * random.uniform(0.55, 1.35) + random.uniform(-25, 25)
        patch = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if random.random() < 0.4:
        patch = patch.rotate(random.uniform(0, 360), resample=Image.BILINEAR)

    mask = Image.new("L", (side, side), 0)
    d = ImageDraw.Draw(mask)
    r = random.random()
    if r < 0.4:                                              # blob
        d.ellipse([1, 1, side - 2, side - 2], fill=255)
    elif r < 0.75:                                           # thin strand, hair-like
        pts = [(random.randrange(side), random.randrange(side)) for _ in range(4)]
        d.line(pts, fill=255, width=random.randint(1, max(2, side // 12)), joint="curve")
    else:                                                    # irregular shard
        pts = [(random.randrange(side), random.randrange(side)) for _ in range(random.randint(3, 6))]
        d.polygon(pts, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.4)))  # soft edge

    px = random.randrange(0, max(1, W - side))
    py = random.randrange(0, max(1, H - side))
    base.paste(patch, (px, py), mask)
    return base


tr = BlobSet(DATA, "train", train=True, splice_p=SPLICE_P)
va = BlobSet(DATA, "val")
print("train", len(tr), "| val", len(va))
x, y = tr[0]
print("sample tensor", tuple(x.shape), "label", float(y))'''))

cells.append(md("""### Eyeball the augmentation

Worth one look — if the synthetic pastes are invisible or absurd, the model
learns the wrong thing. They should look like plausible small foreign objects."""))

cells.append(code(r"""import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(16, 7))
real_idx = [i for i in range(2000) if tr.labels[i] == 0][:5]
for ax, i in zip(axes[0], real_idx):
    ax.imshow(tr._img(i)); ax.set_title("original real", fontsize=9); ax.axis("off")
for ax, i in zip(axes[1], real_idx):
    ax.imshow(synth_splice(tr._img(i), tr._img(random.randrange(len(tr)))))
    ax.set_title("+ synthetic splice", fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()"""))

cells.append(md("## Model"))

cells.append(code(r"""model = timm.create_model(BACKBONE, pretrained=True, num_classes=1, drop_rate=0.3,
                          drop_path_rate=0.2).to(dev)
n_par = sum(p.numel() for p in model.parameters()) / 1e6
print(f"{BACKBONE} | {n_par:.1f}M params")

dl_tr = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=WORKERS,
                   pin_memory=True, drop_last=True, persistent_workers=WORKERS > 0)
dl_va = DataLoader(va, batch_size=BATCH * 2, shuffle=False, num_workers=WORKERS,
                   pin_memory=True, persistent_workers=WORKERS > 0)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
steps = EPOCHS * len(dl_tr)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.15)
scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
lossf = nn.BCEWithLogitsLoss()
SMOOTH = 0.05
print(f"{len(dl_tr)} steps/epoch x {EPOCHS} epochs = {steps} steps")"""))

cells.append(code(r'''@torch.no_grad()
def collect_scores(loader):
    model.eval()
    L, Y = [], []
    for xb, yb in loader:
        xb = xb.to(dev, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
            L.append(model(xb).float().squeeze(1).cpu())
        Y.append(yb)
    return torch.cat(L).numpy(), torch.cat(Y).numpy()


def metrics_at(logits, y, thr=0.0):
    from sklearn.metrics import roc_auc_score
    pred = (logits > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    out = {
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    if len(set(y.tolist())) > 1:
        out["auc"] = float(roc_auc_score(y, logits))
    return out'''))

cells.append(md("""## Train

Watch the gap between train loss and val accuracy. If train keeps improving while
val stalls or drops, that's overfitting — early stopping will halt it."""))

cells.append(code(r'''best_auc, best_ep, patience, bad = -1.0, -1, 3, 0
history = []

for ep in range(1, EPOCHS + 1):
    model.train()
    run, seen, t0 = 0.0, 0, time.time()
    for step, (xb, yb) in enumerate(dl_tr, 1):
        xb = xb.to(dev, non_blocking=True)
        yb = yb.to(dev, non_blocking=True).unsqueeze(1)
        yb = yb * (1 - SMOOTH) + 0.5 * SMOOTH          # label smoothing
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
            loss = lossf(model(xb), yb)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step()
        run += loss.item() * xb.size(0); seen += xb.size(0)
        if step % 200 == 0:
            print(f"  ep{ep} {step}/{len(dl_tr)} loss {run/seen:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {seen/(time.time()-t0):.0f} img/s")

    lg, y = collect_scores(dl_va)
    m = metrics_at(lg, y)
    history.append({"epoch": ep, "train_loss": run / seen, **m})
    print(f"epoch {ep}: train_loss {run/seen:.4f} | val_acc {m['accuracy']:.4f} "
          f"auc {m.get('auc', float('nan')):.4f} | {(time.time()-t0)/60:.1f} min")

    if m.get("auc", 0) > best_auc:
        best_auc, best_ep, bad = m["auc"], ep, 0
        torch.save({"model": model.state_dict(), "backbone": BACKBONE,
                    "img_size": IMG, "epoch": ep, "val_auc": best_auc},
                   os.path.join(OUTDIR, "model_best.pt"))
        print(f"  saved model_best.pt (val auc {best_auc:.4f})")
    else:
        bad += 1
        print(f"  no improvement ({bad}/{patience})")
        if bad >= patience:
            print("early stopping"); break

print(f"\nbest epoch {best_ep}, val AUC {best_auc:.4f}")'''))

cells.append(md("""## Evaluate honestly

Four separate tests. The last two are the ones that matter most — the model has
never seen those food types, or those photos, in any form."""))

cells.append(code(r'''ck = torch.load(os.path.join(OUTDIR, "model_best.pt"), map_location=dev)
model.load_state_dict(ck["model"]); model.eval()
print(f"loaded epoch {ck['epoch']} (val auc {ck['val_auc']:.4f})")

# pick the decision threshold on VAL, never on test
lg_va, y_va = collect_scores(dl_va)
cands = np.quantile(lg_va, np.linspace(0.01, 0.99, 199))
thr = float(max(cands, key=lambda t: metrics_at(lg_va, y_va, t)["accuracy"]))
print(f"threshold chosen on val: {thr:.4f}")

results = {"val": metrics_at(lg_va, y_va, thr)}
store = {"val_logits": lg_va, "val_y": y_va}

for split in ["test", "holdout_unseen_class", "holdout_clean_real"]:
    p = os.path.join(DATA, f"{split}_meta.npz")
    if not os.path.exists(p):
        continue
    ds = BlobSet(DATA, split)
    dl = DataLoader(ds, batch_size=BATCH * 2, shuffle=False, num_workers=WORKERS)
    lg, y = collect_scores(dl)
    results[split] = metrics_at(lg, y, thr)
    store[f"{split}_logits"] = lg; store[f"{split}_y"] = y

np.savez(os.path.join(OUTDIR, "val_test_logits.npz"), threshold=thr, **store)

print(f"\n{'set':24s} {'n':>7} {'acc':>8} {'auc':>8} {'prec':>8} {'rec':>8}")
for k, m in results.items():
    n = m["tp"] + m["fp"] + m["tn"] + m["fn"]
    print(f"{k:24s} {n:7d} {m['accuracy']:8.4f} {m.get('auc', float('nan')):8.4f} "
          f"{m['precision']:8.4f} {m['recall']:8.4f}")

for k in ["holdout_unseen_class", "holdout_clean_real"]:
    if k in results:
        m = results[k]
        n = m["tp"] + m["fp"] + m["tn"] + m["fn"]
        print(f"\n{k}: false-positive rate {m['fp']/max(n,1)*100:.2f}%  "
              f"({m['fp']} of {n} genuine photos wrongly flagged)")

json.dump({"threshold": thr, "best_epoch": ck["epoch"], "backbone": BACKBONE,
           "img_size": IMG, "history": history, "results": results},
          open(os.path.join(OUTDIR, "metrics.json"), "w"), indent=2, default=float)'''))

cells.append(md("""### Sanity check on the numbers

- **Test accuracy 87–95%** — expected, and honest.
- **Above 99%** — something is still leaking. Don't celebrate; tell me and I'll dig.
- **Below 80%** — undertrained. Raise `EPOCHS`, or check the GPU was actually used.
- **High false positives on the two holdouts** — the model is flagging normal food.
  That's the metric that decides whether this is deployable."""))

cells.append(md(r"""## Export to ONNX

This is the file the FastAPI backend loads — no PyTorch in production.

The export wraps the model so it returns **two** things: the logit, and the last
feature map. Because this head is global-pool + linear, the heatmap is just the
classifier weights dotted with that feature map — exact CAM, no gradients needed.
That's what lets the backend show *where* it saw the anomaly while staying on
plain onnxruntime."""))

cells.append(code(r'''class ExportWrapper(nn.Module):
    """Returns (logit, feature_map) so the backend can compute CAM without gradients."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.forward_features(x)                  # B, C, H, W
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)  # B, C
        logit = self.m.get_classifier()(pooled)          # B, 1
        return logit, f


model.eval().to("cpu")
wrapper = ExportWrapper(model).eval()
dummy = torch.randn(1, 3, IMG, IMG)

with torch.no_grad():
    lg_w, fmap = wrapper(dummy)
    lg_m = model(dummy)
assert torch.allclose(lg_w, lg_m, atol=1e-4), "wrapper logit differs from model logit"
print("feature map", tuple(fmap.shape), "| wrapper matches model")

W = model.get_classifier().weight.detach().cpu().numpy()   # (1, C) -> CAM weights
b = model.get_classifier().bias.detach().cpu().numpy()

onnx_path = os.path.join(OUTDIR, "model.onnx")
torch.onnx.export(
    wrapper, dummy, onnx_path,
    input_names=["input"], output_names=["logit", "features"],
    dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}, "features": {0: "batch"}},
    opset_version=17, do_constant_folding=True,
)

try:
    import onnxruntime as ort
except ImportError:
    !pip -q install onnxruntime
    import onnxruntime as ort

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = model(dummy).numpy()
got, feat = sess.run(None, {"input": dummy.numpy()})
diff = float(np.abs(ref - got).max())
print(f"onnx vs pytorch max diff: {diff:.2e}  ->", "OK" if diff < 1e-3 else "MISMATCH")
print(f"features from onnx: {feat.shape}")
print(f"{onnx_path}  ({os.path.getsize(onnx_path)/1e6:.1f} MB)")

np.savez(os.path.join(OUTDIR, "cam_weights.npz"), W=W, b=b)

json.dump({"backbone": BACKBONE, "img_size": IMG, "threshold": thr,
           "mean": MEAN.tolist(), "std": STD.tolist(),
           "letterbox_fill": [114, 114, 114],
           "feature_shape": list(feat.shape[1:]),
           "canonical": {"long_side": 384, "jpeg_quality": 90, "subsampling": "4:2:0"}},
          open(os.path.join(OUTDIR, "model_config.json"), "w"), indent=2)
print("wrote model_config.json and cam_weights.npz")'''))

cells.append(md(r"""## Send these five files back

```
model.onnx            the model itself
model_config.json     input size, threshold, normalisation
cam_weights.npz       classifier weights, for the heatmap
val_test_logits.npz   raw scores — needed to calibrate the confidence
metrics.json          the honest numbers
```

`model_best.pt` is worth keeping as a backup but the backend doesn't need it.

Paste the printed metrics table too — if the numbers look wrong I'd rather catch
it before the backend is wired up."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, indent=1)
print(f"wrote {OUT} ({len(cells)} cells)")
