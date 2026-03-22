"""
preprocessing.py
----------------
Shared OpenCV preprocessing pipeline for digit and text recognition.

Public API
----------
load_image(source, as_grayscale)
binarise(gray_img, method)
find_digit_contours(binary_img, min_area)
find_word_contours(binary_img, dilation_kernel, min_area)
crop_and_centre_digit(binary_img, box, target_size, padding)
annotate_image(original_bgr, boxes, labels, color, thickness)
preprocess_canvas_input(data_url)
full_digit_pipeline(image_source)
full_text_pipeline(image_source)
"""

import base64
import io

import cv2
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_image(source, as_grayscale=True):
    """
    Load an image from a file path, raw bytes, or numpy array.

    Parameters
    ----------
    source       : str | bytes | bytearray | np.ndarray
    as_grayscale : bool — convert to single-channel grayscale when True

    Returns
    -------
    np.ndarray  shape (H, W) uint8 when grayscale, (H, W, 3) BGR otherwise
    """
    if isinstance(source, np.ndarray):
        img = source.copy()
        # Convert to BGR if we got a grayscale array and colour is requested
        if not as_grayscale and len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif isinstance(source, (bytes, bytearray)):
        nparr = np.frombuffer(source, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif isinstance(source, str):
        img = cv2.imread(source, cv2.IMREAD_COLOR)
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    if img is None:
        raise ValueError("Could not decode image — check file path or byte data.")

    if as_grayscale and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img


def load_image_bgr(source):
    """Convenience wrapper: always returns a BGR colour image."""
    return load_image(source, as_grayscale=False)


# ─────────────────────────────────────────────────────────────────────────────
# BINARISATION
# ─────────────────────────────────────────────────────────────────────────────

def binarise(gray_img, method="otsu", block_size=11, C=2):
    """
    Convert a grayscale image to binary (white ink on black background).

    Parameters
    ----------
    gray_img   : np.ndarray (H, W) uint8
    method     : "otsu" | "adaptive"
    block_size : adaptive only — neighbourhood size (must be odd)
    C          : adaptive only — constant subtracted from mean

    Returns
    -------
    binary : np.ndarray (H, W) uint8  — 255 = ink, 0 = background
    """
    if method not in ("otsu", "adaptive"):
        raise ValueError(f"Unknown method '{method}'. Choose 'otsu' or 'adaptive'.")

    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)

    if method == "otsu":
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:  # adaptive
        binary = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=block_size,
            C=C,
        )

    return binary


# ─────────────────────────────────────────────────────────────────────────────
# CONTOUR DETECTION — DIGITS
# ─────────────────────────────────────────────────────────────────────────────

def find_digit_contours(binary_img, min_area=50):
    """
    Find bounding boxes around individual digit contours.

    Parameters
    ----------
    binary_img : np.ndarray (H, W) binary — 255 = ink
    min_area   : ignore contours with pixel area below this threshold

    Returns
    -------
    list of (x, y, w, h) sorted left → right
    """
    contours, _ = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        boxes.append(cv2.boundingRect(cnt))

    boxes.sort(key=lambda b: b[0])
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# CONTOUR DETECTION — WORDS
# ─────────────────────────────────────────────────────────────────────────────

def find_word_contours(binary_img, dilation_kernel=(30, 5), min_area=200):
    """
    Detect word-level regions by dilating horizontally to merge characters,
    then finding external contours of the merged blobs.

    Parameters
    ----------
    binary_img      : np.ndarray (H, W) binary — 255 = ink
    dilation_kernel : (width, height) of the rectangular structuring element
    min_area        : ignore blobs smaller than this

    Returns
    -------
    list of (x, y, w, h) sorted top → bottom, then left → right
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, dilation_kernel)
    dilated = cv2.dilate(binary_img, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        boxes.append(cv2.boundingRect(cnt))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# DIGIT CROP — MNIST CONVENTION
# ─────────────────────────────────────────────────────────────────────────────

def crop_and_centre_digit(binary_img, box, target_size=28, padding=4):
    """
    Crop a digit region from the binary image and centre it on a
    target_size × target_size canvas (MNIST convention: white digit, black bg).

    Parameters
    ----------
    binary_img  : np.ndarray (H, W) binary uint8
    box         : (x, y, w, h)
    target_size : output canvas side length in pixels
    padding     : extra pixels added around the bounding box before cropping

    Returns
    -------
    np.ndarray (target_size, target_size) float32 in [0, 1]
    """
    x, y, w, h = box
    H, W = binary_img.shape

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(W, x + w + padding)
    y2 = min(H, y + h + padding)

    crop = binary_img[y1:y2, x1:x2]

    # Scale to fit inside (target_size - 2*padding) preserving aspect ratio
    inner = target_size - 2 * padding
    ch, cw = crop.shape
    scale = inner / max(ch, cw)
    new_w = max(1, int(cw * scale))
    new_h = max(1, int(ch * scale))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Place on blank canvas, centred
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = crop

    return canvas.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_image(original_bgr, boxes, labels, color=(0, 200, 0), thickness=2):
    """
    Draw bounding boxes and labels on a copy of original_bgr.

    Parameters
    ----------
    original_bgr : np.ndarray (H, W, 3) BGR
    boxes        : list of (x, y, w, h)
    labels       : list of str — one per box
    color        : BGR tuple for rectangle and label background
    thickness    : rectangle border thickness in pixels

    Returns
    -------
    np.ndarray (H, W, 3) BGR with annotations drawn
    """
    annotated = original_bgr.copy()

    for (x, y, w, h), label in zip(boxes, labels):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
        )
        # Label background rectangle
        cv2.rectangle(
            annotated,
            (x, max(0, y - th - baseline - 4)),
            (x + tw, y),
            color, -1
        )
        cv2.putText(
            annotated, label,
            (x, max(th, y - baseline - 2)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (0, 0, 0), 1, cv2.LINE_AA
        )

    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# CANVAS INPUT (HTML5 Canvas → grayscale array)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_canvas_input(data_url):
    """
    Decode a base64 PNG data URL from an HTML5 Canvas and return a
    grayscale uint8 numpy array.

    The canvas sends white strokes on a transparent background.
    Transparent pixels are mapped to black so the result follows
    MNIST convention (white digit on black background).

    Parameters
    ----------
    data_url : str  e.g. "data:image/png;base64,iVBORw0KGgo..."

    Returns
    -------
    np.ndarray (H, W) uint8
    """
    if "," in data_url:
        data_url = data_url.split(",")[1]

    img_bytes = base64.b64decode(data_url)
    img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
    img_np = np.array(img_pil)

    alpha = img_np[:, :, 3]
    rgb = img_np[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Transparent pixels → black background
    result = np.where(alpha > 0, gray, np.zeros_like(gray)).astype(np.uint8)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def full_digit_pipeline(image_source):
    """
    End-to-end preprocessing for digit recognition.

    Returns
    -------
    gray         : (H, W) uint8 grayscale
    binary       : (H, W) uint8 binary
    boxes        : list of (x, y, w, h)
    digit_crops  : list of (28, 28) float32 arrays
    bgr_original : (H, W, 3) uint8 BGR for annotation
    """
    gray = load_image(image_source, as_grayscale=True)
    bgr_original = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    binary = binarise(gray, method="otsu")
    boxes = find_digit_contours(binary)
    digit_crops = [crop_and_centre_digit(binary, box) for box in boxes]
    return gray, binary, boxes, digit_crops, bgr_original


def full_text_pipeline(image_source):
    """
    End-to-end preprocessing for text (word) recognition.

    Returns
    -------
    gray         : (H, W) uint8 grayscale
    binary       : (H, W) uint8 binary
    boxes        : list of (x, y, w, h) word-level boxes
    word_crops   : list of grayscale crops (variable size)
    bgr_original : (H, W, 3) uint8 BGR for annotation
    """
    gray = load_image(image_source, as_grayscale=True)
    bgr_original = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    binary = binarise(gray, method="adaptive")
    boxes = find_word_contours(binary)
    word_crops = [gray[y:y + h, x:x + w] for (x, y, w, h) in boxes]
    return gray, binary, boxes, word_crops, bgr_original
