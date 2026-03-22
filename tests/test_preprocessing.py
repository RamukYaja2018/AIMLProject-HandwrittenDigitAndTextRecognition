"""
tests/test_preprocessing.py
----------------------------
Unit tests for the OpenCV preprocessing pipeline (preprocessing.py).
No trained model weights needed.

Run with:
    pytest tests/ -v
"""

import base64
import io
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocessing import (
    annotate_image,
    binarise,
    crop_and_centre_digit,
    find_digit_contours,
    find_word_contours,
    load_image,
    preprocess_canvas_input,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def white_gray():
    """100×100 all-white grayscale image (blank page)."""
    return np.full((100, 100), 255, dtype=np.uint8)


@pytest.fixture
def digit_gray():
    """100×100 white image with a single black filled rectangle (one 'digit')."""
    img = np.full((100, 100), 255, dtype=np.uint8)
    cv2.rectangle(img, (30, 20), (70, 80), 0, -1)
    return img


@pytest.fixture
def two_digit_gray():
    """100×200 white image with two separated black rectangles (two 'digits')."""
    img = np.full((100, 200), 255, dtype=np.uint8)
    cv2.rectangle(img, (10, 20), (50, 80), 0, -1)
    cv2.rectangle(img, (130, 20), (180, 80), 0, -1)
    return img


@pytest.fixture
def bgr_img():
    """100×100 solid-colour BGR image."""
    return np.full((100, 100, 3), 180, dtype=np.uint8)


# ── load_image ────────────────────────────────────────────────────────────────

class TestLoadImage:
    def test_accepts_numpy_array_gray(self, digit_gray):
        out = load_image(digit_gray, as_grayscale=True)
        assert out.shape == (100, 100)

    def test_converts_gray_array_to_bgr(self, digit_gray):
        out = load_image(digit_gray, as_grayscale=False)
        assert len(out.shape) == 3
        assert out.shape[2] == 3

    def test_raises_on_corrupt_bytes(self):
        with pytest.raises(ValueError):
            load_image(b"not_image_bytes")

    def test_raises_on_unsupported_type(self):
        with pytest.raises(TypeError):
            load_image(42)


# ── binarise ─────────────────────────────────────────────────────────────────

class TestBinarise:
    def test_shape_preserved(self, digit_gray):
        assert binarise(digit_gray).shape == digit_gray.shape

    def test_dtype_uint8(self, digit_gray):
        assert binarise(digit_gray).dtype == np.uint8

    def test_only_binary_values(self, digit_gray):
        binary = binarise(digit_gray)
        assert set(np.unique(binary)).issubset({0, 255})

    def test_otsu_method(self, digit_gray):
        binary = binarise(digit_gray, method="otsu")
        assert binary is not None

    def test_adaptive_method(self, digit_gray):
        binary = binarise(digit_gray, method="adaptive")
        assert binary is not None

    def test_invalid_method_raises(self, digit_gray):
        with pytest.raises(ValueError):
            binarise(digit_gray, method="magic")

    def test_ink_pixels_are_white_after_inv_threshold(self, digit_gray):
        """Dark ink → white (255) after THRESH_BINARY_INV."""
        binary = binarise(digit_gray, method="otsu")
        # Centre of the black rectangle should be white after inversion
        assert binary[50, 50] == 255


# ── find_digit_contours ───────────────────────────────────────────────────────

class TestFindDigitContours:
    def test_returns_list(self, digit_gray):
        binary = binarise(digit_gray)
        assert isinstance(find_digit_contours(binary), list)

    def test_one_digit_detected(self, digit_gray):
        binary = binarise(digit_gray)
        assert len(find_digit_contours(binary)) == 1

    def test_two_digits_detected(self, two_digit_gray):
        binary = binarise(two_digit_gray)
        assert len(find_digit_contours(binary)) == 2

    def test_sorted_left_to_right(self, two_digit_gray):
        binary = binarise(two_digit_gray)
        boxes  = find_digit_contours(binary)
        assert boxes[0][0] < boxes[1][0]

    def test_box_is_four_tuple(self, digit_gray):
        binary = binarise(digit_gray)
        box    = find_digit_contours(binary)[0]
        assert len(box) == 4

    def test_blank_image_no_contours(self, white_gray):
        binary = binarise(white_gray)
        assert find_digit_contours(binary, min_area=50) == []


# ── find_word_contours ────────────────────────────────────────────────────────

class TestFindWordContours:
    def test_returns_list(self, two_digit_gray):
        binary = binarise(two_digit_gray)
        assert isinstance(find_word_contours(binary), list)

    def test_blank_image_returns_empty(self, white_gray):
        binary = binarise(white_gray)
        assert find_word_contours(binary) == []


# ── crop_and_centre_digit ─────────────────────────────────────────────────────

class TestCropAndCentreDigit:
    def _get_box(self, digit_gray):
        binary = binarise(digit_gray)
        return binarise(digit_gray), find_digit_contours(binary)[0]

    def test_output_shape_28x28(self, digit_gray):
        binary = binarise(digit_gray)
        box    = find_digit_contours(binary)[0]
        crop   = crop_and_centre_digit(binary, box)
        assert crop.shape == (28, 28)

    def test_output_float32(self, digit_gray):
        binary = binarise(digit_gray)
        box    = find_digit_contours(binary)[0]
        assert crop_and_centre_digit(binary, box).dtype == np.float32

    def test_values_in_zero_one(self, digit_gray):
        binary = binarise(digit_gray)
        box    = find_digit_contours(binary)[0]
        crop   = crop_and_centre_digit(binary, box)
        assert crop.min() >= 0.0
        assert crop.max() <= 1.0


# ── annotate_image ────────────────────────────────────────────────────────────

class TestAnnotateImage:
    def test_output_shape_unchanged(self, bgr_img):
        out = annotate_image(bgr_img, [(10, 10, 30, 30)], ["5"])
        assert out.shape == bgr_img.shape

    def test_original_not_modified(self, bgr_img):
        orig = bgr_img.copy()
        annotate_image(bgr_img, [(10, 10, 20, 20)], ["3"])
        np.testing.assert_array_equal(bgr_img, orig)

    def test_empty_inputs_returns_copy(self, bgr_img):
        out = annotate_image(bgr_img, [], [])
        assert out.shape == bgr_img.shape


# ── preprocess_canvas_input ───────────────────────────────────────────────────

class TestPreprocessCanvasInput:
    def _make_data_url(self):
        img = np.full((20, 20, 4), 255, dtype=np.uint8)
        _, buf = cv2.imencode(".png", img)
        b64 = base64.b64encode(buf.tobytes()).decode()
        return f"data:image/png;base64,{b64}"

    def test_returns_numpy_array(self):
        result = preprocess_canvas_input(self._make_data_url())
        assert isinstance(result, np.ndarray)

    def test_output_is_2d_grayscale(self):
        result = preprocess_canvas_input(self._make_data_url())
        assert len(result.shape) == 2

    def test_strips_data_url_prefix(self):
        result = preprocess_canvas_input(self._make_data_url())
        assert result is not None
