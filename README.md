# Handwritten Digit & Text Recognition

A two-stage handwriting recognition system.

| Stage | Task | Model | Dataset | Output |
|---|---|---|---|---|
| 1 | Digit recognition (0–9) | CNN | MNIST | `models/digit_model.h5` |
| 2 | Word / sentence recognition | CRNN + CTC | IAM Handwriting | `models/text_model_inference.h5` |

Both models are served through a Flask web interface with a live canvas drawing pad and image upload.

---

## Demo Video

📹 [Watch the demo](https://drive.google.com/file/d/1PxAi0NUAKFEbI_mbhsMIwHf3AivOljuy/view?usp=sharing)

---

## Project Structure

```
handwriting_recognition/
│
├── mnist_pipeline.py            # Stage 1: MNIST data, CNN model, training, evaluation
├── crnn_pipeline.py             # Stage 2: IAM parsing, CRNN model, CTC loss, CER/WER
├── preprocessing.py             # Shared OpenCV pipeline (binarise, contours, annotate)
├── app.py                       # Flask server
│
├── templates/
│   └── index.html               # Web UI: canvas pad + upload + annotated results
│
├── static/                      # (reserved for future static assets)
│
├── models/                      # Created automatically on first training run
│   ├── digit_model.h5           # MNIST CNN weights
│   ├── text_model.h5            # CRNN training checkpoint
│   └── text_model_inference.h5  # CRNN inference model (loaded by Flask)
│
├── data/                        # IAM dataset — NOT committed to repo
│   ├── words.txt
│   └── words/
│       └── a01/
│           └── a01-000u/
│               └── a01-000u-00-00.png
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py    # Unit tests: load_image, binarise, contours, crop, annotate
│   └── test_prediction.py       # Unit tests: opencv_preprocess, vocab, CTC decoder
│
├── requirements.txt
└── README.md
```

---

## Prerequisites

| Item | Requirement |
|---|---|
| Python | 3.9 – 3.11 (tested on 3.10) |
| OS | Linux (Ubuntu 20.04+). macOS also works. |
| GPU | Not required. All code runs on CPU. |
| RAM | 4 GB minimum; 8 GB recommended for CRNN training |
| Browser | Chrome or Firefox (for the canvas drawing pad) |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/handwriting_recognition.git
cd handwriting_recognition

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## Dataset Setup

### MNIST — automatic
MNIST downloads automatically the first time you run `mnist_pipeline.py`. No manual steps needed.

### IAM Handwriting Dataset

1. Register (free) at: **https://fki.tic.heia-fr.ch/databases/iam-handwriting-database**

2. Download these two items from the IAM website:
   - `words.tgz` — word-level images (~180 MB)
   - `ascii/words.txt` — ground-truth labels

3. Extract and place them:

```bash
mkdir -p data/words
tar -xzf words.tgz -C data/words   # extracts into data/words/a01/... etc.
cp words.txt data/words.txt
```

4. Verify the structure:
```
data/
  words.txt
  words/
    a01/
      a01-000u/
        a01-000u-00-00.png
```

> **Note:** The `data/` directory is git-ignored. Do not commit IAM images to the repository.

---

## Training — Stage 1 (MNIST CNN)

```bash
source venv/bin/activate
python mnist_pipeline.py
```

**What happens:**
- Downloads MNIST automatically (cached after first run)
- Trains CNN for up to 30 epochs with early stopping
- Saves best model to `models/digit_model.h5`
- Prints test accuracy (target ≥ 99%), per-class precision/recall/F1
- Saves `confusion_matrix_mnist.png` and `training_history_mnist.png`

**Approximate time on CPU:** 10–20 minutes

---

## Training — Stage 2 (CRNN + CTC)

```bash
source venv/bin/activate
python crnn_pipeline.py
```

**What happens:**
- Parses `data/words.txt` and loads word images from `data/words/`
- Splits 80 / 10 / 10 for train / val / test
- Trains CRNN for up to 50 epochs with early stopping (patience=7)
- Saves `models/text_model.h5` (training model) and `models/text_model_inference.h5` (Flask model)
- Prints CER and WER on the test split

**Approximate time on CPU:** 2–4 hours (reduce `EPOCHS = 50` to `EPOCHS = 20` in `crnn_pipeline.py` to speed up)

---

## Running the Flask App

> Both models must be trained before starting the server.

```bash
source venv/bin/activate
python app.py
```

Open **http://localhost:5000** in your browser.

### API reference

| Method | Endpoint | Input | Output |
|---|---|---|---|
| `GET` | `/health` | — | `{"status": "ok"}` |
| `POST` | `/predict-digit` | `file` (multipart) or `canvas` (JSON base64) | `{"digit", "confidence", "results", "annotated"}` |
| `POST` | `/predict-text` | `file` (multipart) | `{"text", "words", "annotated"}` |

```bash
# Health check
curl http://localhost:5000/health

# Digit prediction from file
curl -X POST -F "file=@digit.png" http://localhost:5000/predict-digit

# Text prediction from file
curl -X POST -F "file=@sentence.png" http://localhost:5000/predict-text
```

---

## Running Tests

No model weights needed — all tests use synthetic data.

```bash
source venv/bin/activate
pytest tests/ -v
```

Test coverage:
- `test_preprocessing.py` — `load_image`, `binarise`, `find_digit_contours`, `find_word_contours`, `crop_and_centre_digit`, `annotate_image`, `preprocess_canvas_input`
- `test_prediction.py` — `opencv_preprocess`, character vocabulary, `encode_label`, `ctc_decode_prediction`, `preprocess_word_array`, `preprocess_word_image`

---

## Results

### Stage 1 — MNIST

| Metric | Value |
|---|---|
| Test accuracy | ≥ 99.0% |
| Architecture | 3× (Conv2D + BatchNorm + ReLU) + MaxPool + Dropout, then 2 Dense |
| Augmentation | Rotation ±10°, width/height shift ±10%, zoom ±10% |
| Optimiser | Adam with ReduceLROnPlateau and EarlyStopping |

### Stage 2 — CRNN (IAM)

| Metric | Value |
|---|---|
| CER | *(fill after training)* |
| WER | *(fill after training)* |
| Architecture | 5× Conv2D → Reshape → BiLSTM × 2 → Dense softmax → CTC |
| Optimiser | Adam with ReduceLROnPlateau and EarlyStopping (patience=7) |

---

## Architecture Summary

```
Stage 1 — Digit CNN
  Input (28×28×1)
  Block 1: Conv2D(32)×2 + BN + ReLU → MaxPool(2,2) → Dropout(0.25)
  Block 2: Conv2D(64)×2 + BN + ReLU → MaxPool(2,2) → Dropout(0.25)
  Block 3: Conv2D(128)   + BN + ReLU → MaxPool(2,2) → Dropout(0.25)
  Head   : Dense(256) + BN → Dense(128) → Dense(10, softmax)

Stage 2 — CRNN
  Input (32×128×1)
  CNN: Conv(64)→Pool(2,2)→Conv(128)→Pool(2,2)→Conv(256)×2+BN→Pool(2,1)
       →Conv(512)×2+BN→Pool(2,1)→Conv(512) valid   → (1×31×512)
  Reshape: (31, 512)
  RNN: BiLSTM(256, dropout=0.25) × 2
  Out: Dense(NUM_CLASSES, softmax) → CTC greedy decode
```

---

## Important Notes

- The `data/` directory is in `.gitignore`. IAM dataset files must not be committed.
- Canvas strokes are white on black (MNIST convention). The preprocessing pipeline handles inversion automatically for uploaded images.
- The Flask app uses lazy model loading — models are loaded on the first request, not at startup.
- `seaborn` is required for the MNIST confusion matrix heatmap (`confusion_matrix_mnist.png`).
- Use `opencv-python-headless` (not `opencv-python`) on Linux servers without a display.
