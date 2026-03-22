"""
tests/test_prediction.py
-------------------------
Unit tests for prediction helper functions in mnist_pipeline.py
and crnn_pipeline.py.  No trained model weights are required.

Run with:
    pytest tests/ -v
"""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mnist_pipeline import opencv_preprocess
from crnn_pipeline import (
    CHAR_TO_IDX,
    CHARS,
    IDX_TO_CHAR,
    IMG_HEIGHT,
    IMG_WIDTH,
    MAX_LABEL_LEN,
    NUM_CLASSES,
    ctc_decode_prediction,
    encode_label,
    preprocess_word_array,
    preprocess_word_image,
)


# ─────────────────────────────────────────────────────────────────────────────
# mnist_pipeline — opencv_preprocess
# ─────────────────────────────────────────────────────────────────────────────

class TestOpenCVPreprocess:
    """
    opencv_preprocess takes a raw uint8 grayscale array of any size
    and returns a (28, 28, 1) float32 array.
    """

    def _gray(self, h=50, w=50, fill=128):
        return np.full((h, w), fill, dtype=np.uint8)

    def test_output_shape(self):
        assert opencv_preprocess(self._gray()).shape == (28, 28, 1)

    def test_output_dtype_float32(self):
        assert opencv_preprocess(self._gray()).dtype == np.float32

    def test_output_range_0_1(self):
        out = opencv_preprocess(self._gray())
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_non_square_input(self):
        assert opencv_preprocess(self._gray(h=30, w=80)).shape == (28, 28, 1)

    def test_white_image(self):
        assert opencv_preprocess(self._gray(fill=255)).shape == (28, 28, 1)

    def test_black_image(self):
        assert opencv_preprocess(self._gray(fill=0)).shape == (28, 28, 1)

    def test_large_input(self):
        assert opencv_preprocess(self._gray(h=300, w=300)).shape == (28, 28, 1)


# ─────────────────────────────────────────────────────────────────────────────
# crnn_pipeline — character vocabulary
# ─────────────────────────────────────────────────────────────────────────────

class TestCharacterVocabulary:
    def test_all_lowercase_in_vocab(self):
        for c in "abcdefghijklmnopqrstuvwxyz":
            assert c in CHAR_TO_IDX, f"Missing: '{c}'"

    def test_all_uppercase_in_vocab(self):
        for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            assert c in CHAR_TO_IDX, f"Missing: '{c}'"

    def test_all_digits_in_vocab(self):
        for c in "0123456789":
            assert c in CHAR_TO_IDX, f"Missing: '{c}'"

    def test_no_index_zero(self):
        """Index 0 is reserved for CTC blank — no character may use it."""
        for c, idx in CHAR_TO_IDX.items():
            assert idx != 0, f"Char '{c}' incorrectly mapped to CTC blank index 0"

    def test_idx_to_char_is_exact_inverse(self):
        for c, idx in CHAR_TO_IDX.items():
            assert IDX_TO_CHAR[idx] == c

    def test_num_classes_is_vocab_plus_blank(self):
        assert NUM_CLASSES == len(CHARS) + 1


# ─────────────────────────────────────────────────────────────────────────────
# crnn_pipeline — encode_label
# ─────────────────────────────────────────────────────────────────────────────

class TestEncodeLabel:
    def test_length_matches_word(self):
        assert len(encode_label("hello")) == 5

    def test_all_elements_are_ints(self):
        assert all(isinstance(i, int) for i in encode_label("Test"))

    def test_round_trip(self):
        word    = "Hello"
        encoded = encode_label(word)
        decoded = "".join(IDX_TO_CHAR[i] for i in encoded)
        assert decoded == word

    def test_single_character(self):
        for c in "aZ5":
            enc = encode_label(c)
            assert len(enc) == 1
            assert enc[0] == CHAR_TO_IDX[c]


# ─────────────────────────────────────────────────────────────────────────────
# crnn_pipeline — ctc_decode_prediction
# ─────────────────────────────────────────────────────────────────────────────

class TestCTCDecode:
    def _blank_pred(self, T=10):
        """All-blank prediction: argmax always = 0."""
        p = np.zeros((T, NUM_CLASSES), dtype=np.float32)
        p[:, 0] = 1.0
        return p

    def test_all_blank_returns_empty_string(self):
        assert ctc_decode_prediction(self._blank_pred()) == ""

    def test_output_is_string(self):
        assert isinstance(ctc_decode_prediction(self._blank_pred()), str)

    def test_single_char_decoded(self):
        pred = self._blank_pred(T=5)
        a_idx = CHAR_TO_IDX["a"]
        pred[2, 0] = 0.0
        pred[2, a_idx] = 1.0
        assert "a" in ctc_decode_prediction(pred)

    def test_repeated_same_char_collapsed_to_one(self):
        """CTC rule: consecutive identical tokens with no blank → collapse to one."""
        pred  = self._blank_pred(T=8)
        a_idx = CHAR_TO_IDX["a"]
        for t in range(4):
            pred[t, 0]     = 0.0
            pred[t, a_idx] = 1.0
        assert ctc_decode_prediction(pred) == "a"

    def test_two_chars_separated_by_blank(self):
        """Two different chars with a blank in between should both appear."""
        pred  = self._blank_pred(T=5)
        a_idx = CHAR_TO_IDX["a"]
        b_idx = CHAR_TO_IDX["b"]
        # position 0 → 'a', 1 → blank, 2 → 'b'
        pred[0, 0] = 0.0; pred[0, a_idx] = 1.0
        pred[2, 0] = 0.0; pred[2, b_idx] = 1.0
        result = ctc_decode_prediction(pred)
        assert "a" in result
        assert "b" in result


# ─────────────────────────────────────────────────────────────────────────────
# crnn_pipeline — preprocess_word_array
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessWordArray:
    def _gray(self, h=50, w=200):
        img = np.full((h, w), 255, dtype=np.uint8)
        cv2.putText(img, "hello", (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        return img

    def test_output_shape(self):
        out = preprocess_word_array(self._gray())
        assert out.shape == (IMG_HEIGHT, IMG_WIDTH, 1)

    def test_output_dtype_float32(self):
        assert preprocess_word_array(self._gray()).dtype == np.float32

    def test_output_range_0_1(self):
        out = preprocess_word_array(self._gray())
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_wide_image_cropped_to_width(self):
        wide = np.full((50, 500), 255, dtype=np.uint8)
        out  = preprocess_word_array(wide)
        assert out.shape == (IMG_HEIGHT, IMG_WIDTH, 1)

    def test_narrow_image_padded_to_width(self):
        narrow = np.full((50, 20), 255, dtype=np.uint8)
        out    = preprocess_word_array(narrow)
        assert out.shape == (IMG_HEIGHT, IMG_WIDTH, 1)


# ─────────────────────────────────────────────────────────────────────────────
# crnn_pipeline — preprocess_word_image (file-based)
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessWordImage:
    def _write_png(self, tmp_path):
        img  = np.full((50, 200), 255, dtype=np.uint8)
        cv2.putText(img, "test", (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        path = str(tmp_path / "word.png")
        cv2.imwrite(path, img)
        return path

    def test_output_shape(self, tmp_path):
        out = preprocess_word_image(self._write_png(tmp_path))
        assert out.shape == (IMG_HEIGHT, IMG_WIDTH, 1)

    def test_output_dtype(self, tmp_path):
        assert preprocess_word_image(self._write_png(tmp_path)).dtype == np.float32

    def test_output_range(self, tmp_path):
        out = preprocess_word_image(self._write_png(tmp_path))
        assert 0.0 <= out.min() and out.max() <= 1.0

    def test_nonexistent_path_returns_none(self):
        assert preprocess_word_image("/no/such/file.png") is None
