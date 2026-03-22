"""
app.py
------
Flask web application for handwritten digit and text recognition.

Endpoints
---------
GET  /              — main web interface
GET  /health        — service health check
POST /predict-digit — returns digit + confidence for a drawn or uploaded image
POST /predict-text  — returns recognised text string for an uploaded image

Run
---
    python app.py
    Open http://localhost:5000
"""

import base64
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from mnist_pipeline import load_digit_model, predict_digit
from crnn_pipeline import load_text_model, predict_text
from preprocessing import (
    annotate_image,
    binarise,
    crop_and_centre_digit,
    find_digit_contours,
    find_word_contours,
    load_image,
    preprocess_canvas_input,
)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload limit

# ── Lazy model loading (loaded once on first request) ─────────────────────────
_DIGIT_MODEL = None
_TEXT_MODEL  = None


def get_digit_model():
    global _DIGIT_MODEL
    if _DIGIT_MODEL is None:
        _DIGIT_MODEL = load_digit_model()
    return _DIGIT_MODEL


def get_text_model():
    global _TEXT_MODEL
    if _TEXT_MODEL is None:
        _TEXT_MODEL = load_text_model()
    return _TEXT_MODEL


# ── Utility helpers ───────────────────────────────────────────────────────────

def bgr_to_data_url(bgr_img):
    """Encode a BGR numpy image as a base64 PNG data URL."""
    _, buf = cv2.imencode(".png", bgr_img)
    b64    = base64.b64encode(buf).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "handwriting-recognition"})


@app.route("/predict-digit", methods=["POST"])
def predict_digit_endpoint():
    """
    Accept a digit image and return the recognised digit.

    Request (one of):
      - multipart/form-data with field "file"  (PNG / JPEG upload)
      - application/json with field "canvas"   (base64 data URL from HTML5 Canvas)

    Response JSON
    -------------
    {
      "digit"      : int,
      "confidence" : float,
      "results"    : [{"digit": int, "confidence": float, "box": [x,y,w,h]}, ...],
      "annotated"  : "data:image/png;base64,..."
    }
    """
    model = get_digit_model()

    try:
        # ── Decode incoming image ─────────────────────────────────────────────
        if "file" in request.files:
            raw_bytes = request.files["file"].read()
            gray      = load_image(raw_bytes, as_grayscale=True)
        elif request.is_json and "canvas" in request.json:
            gray = preprocess_canvas_input(request.json["canvas"])
        else:
            return jsonify({"error": "No image provided. Send 'file' or 'canvas'."}), 400

        bgr    = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        binary = binarise(gray, method="otsu")
        boxes  = find_digit_contours(binary)

        if not boxes:
            return jsonify({"error": "No digits detected in the image."}), 422

        # ── Predict each detected digit ───────────────────────────────────────
        # We pass the raw grayscale crop to predict_digit so that
        # opencv_preprocess inside it can run on the original pixel values.
        # crop_and_centre_digit is only used to get the bounding box geometry;
        # the actual model input is derived from the grayscale image directly.
        results = []
        labels  = []
        for box in boxes:
            x, y, w, h = box
            # Raw grayscale crop — predict_digit handles resizing & thresholding
            gray_crop       = gray[y:y + h, x:x + w]
            digit, conf     = predict_digit(model, gray_crop)
            label           = f"{digit} ({conf*100:.0f}%)"
            results.append({"digit": digit, "confidence": round(conf, 4), "box": list(box)})
            labels.append(label)

        annotated = annotate_image(bgr, boxes, labels)
        best      = max(results, key=lambda r: r["confidence"])

        return jsonify({
            "digit"      : best["digit"],
            "confidence" : best["confidence"],
            "results"    : results,
            "annotated"  : bgr_to_data_url(annotated),
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/predict-text", methods=["POST"])
def predict_text_endpoint():
    """
    Accept a handwritten text image and return the recognised text.

    Request (multipart/form-data):
      - file : PNG or JPEG image

    Response JSON
    -------------
    {
      "text"      : str,
      "words"     : [{"text": str, "box": [x,y,w,h]}, ...],
      "annotated" : "data:image/png;base64,..."
    }
    """
    model = get_text_model()

    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Send a 'file' field."}), 400

        raw_bytes = request.files["file"].read()
        gray      = load_image(raw_bytes, as_grayscale=True)
        bgr       = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        binary = binarise(gray, method="adaptive")
        boxes  = find_word_contours(binary)

        if not boxes:
            return jsonify({"error": "No text detected in the image."}), 422

        word_results = []
        labels       = []
        for box in boxes:
            x, y, w, h = box
            crop        = gray[y:y + h, x:x + w]
            text        = predict_text(model, crop)
            word_results.append({"text": text, "box": list(box)})
            labels.append(text)

        full_text = " ".join(r["text"] for r in word_results)
        annotated = annotate_image(bgr, boxes, labels, color=(0, 150, 255))

        return jsonify({
            "text"      : full_text,
            "words"     : word_results,
            "annotated" : bgr_to_data_url(annotated),
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Handwriting Recognition Server …")
    print("Open http://localhost:5000 in your browser.")
    app.run(host="0.0.0.0", port=5000, debug=False)
