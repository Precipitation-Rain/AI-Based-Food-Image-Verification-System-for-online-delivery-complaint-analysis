# 🍱 AI-Based Food Image Verification System

Detects whether a food photo has had a foreign object, such as a hair, insect or piece of plastic, **digitally pasted into it**. Built to screen photos sent with food-delivery refund claims.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-005CED?style=flat&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

![The app flags a manipulated photo and shows where the model looked](docs/app-screenshot.png)

## Results

EfficientNetV2-S at 384 px, tested on 9,498 images the model never saw:

| Metric | Score |
|---|---|
| Accuracy | **86.5%** |
| AUC | **0.937** |
| Precision | 90.5% |
| Recall (fakes caught) | 81.5% |
| Genuine photos wrongly flagged | 8.5% |
| False positives on 51 unseen food types | 10.0% |

### Three-way decisions

The model doesn't have to decide every case. Uncertain photos go to a person:

| Manipulation probability | Verdict | Action |
|---|---|---|
| 0.95 or above | Manipulated | Reject refund |
| 0.20 to 0.95 | Uncertain | Manual review |
| 0.20 or below | Authentic | Approve refund |

On the test set, 69% of cases are decided automatically with **94.5% accuracy**, and only 0.38% of genuine photos are rejected automatically.

## The data leak

The most important step in this project was finding out that the dataset could be solved without looking at the images.

A classifier that read **only the JPEG headers** separated real from manipulated photos with 100% accuracy. Real photos carried camera metadata and the manipulated ones didn't, and the two groups were saved with different compression settings. Any model trained on that data would score almost perfectly and then fail on real complaints.

Every image was therefore re-encoded through one identical path:

| | Before | After |
|---|---|---|
| Header-only accuracy | 100% | 50.9% |
| Header-only AUC | 1.000 | 0.504 |

After the fix, headers are no better than a coin toss, so the model has to learn from the pixels. The audit results are in [`reports/`](reports).

## How it works

```mermaid
flowchart LR
    A[Uploaded photo] --> B[Clean and re-encode]
    B --> C[EfficientNetV2-S, ONNX]
    C --> D[Calibrated probability]
    D --> E[Verdict and action]
    C --> F[Attention heatmap]
    B --> G[Forensic diagnostics]
```

- **Same cleaning in training and production:** preprocessing, model and calibration are loaded as one object.
- **Paired training data:** 47,500 real photos, each with a manipulated twin. Twins always stay in the same split.
- **Calibrated confidence:** temperature scaling cut the calibration error from 0.022 to 0.014.
- **Forensic scores are only diagnostics:** ELA, noise and FFT scores are shown to reviewers but not used in the verdict, because they measured close to chance (AUC 0.49 to 0.53).

## Run it

```bash
git clone https://github.com/Precipitation-Rain/AI-Generated-Food-Image-Detection.git
cd AI-Generated-Food-Image-Detection/backend
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Then open `frontend/index.html` in a browser. The trained model is included, and it runs on a CPU.

### API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Check one image: verdict, confidence, forensic scores and heatmap |
| `POST /predict/batch` | Check up to 10 images |
| `GET /cases` | Recent checks |
| `GET /cases/export` | Recent checks as CSV |
| `GET /info` | Model version and metrics |
| `GET /health` | Service status |

```bash
curl -F "file=@photo.jpg" http://localhost:8000/predict
```

Interactive API docs are at `http://localhost:8000/docs`. Set `CORS_ORIGINS` before deploying; it allows every origin by default.

### Tests

```bash
cd backend
python test_pipeline.py
```

Runs 52 checks on preprocessing, calibration, inference and the API.

## Project structure

```
├── backend/
│   ├── main.py                # FastAPI service
│   ├── pipeline.py            # Preprocessing, model and calibration
│   ├── build_bundle.py        # Packages a trained model for the API
│   ├── test_pipeline.py
│   └── food_forensics_v1/     # Trained model bundle
├── frontend/index.html        # Web interface, no build step
├── notebooks/train.ipynb      # Training notebook (GPU)
├── scripts/                   # Leak audit and data preparation
└── reports/                   # Leak audit and forensic measurements
```

## Retraining

The dataset is not included because of its size. Put it under `data/`, or set `FOOD_DATA_ROOT` to its location, then run the scripts in order from `00` to `05`. Copy the resulting `prepared/packed/` folder next to `notebooks/train.ipynb` and run the notebook on a GPU. Finally, package the output:

```bash
cd backend
python build_bundle.py --from ../gpu_outputs --out food_forensics_v1 --review-low 0.20 --review-high 0.95
```

## Limitations

- The training fakes are all **pasted objects**. Images repainted with generative tools such as Stable Diffusion or Firefly leave different traces, and detection isn't guaranteed.
- This model was trained for 5 epochs because of memory limits, so there is room to improve.
- The heatmap is a hint about where the model looked, not proof of where an edit was made.
- Case history is held in memory and clears when the server restarts.

## Author

**Rajvardhan Shewale** · [GitHub](https://github.com/Precipitation-Rain) · [LinkedIn](https://www.linkedin.com/in/rajvardhanshewale/) · [Portfolio](https://sites.google.com/view/rajvardhanshewale1771/home)
