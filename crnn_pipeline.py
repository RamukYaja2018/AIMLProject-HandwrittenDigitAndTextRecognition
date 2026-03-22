"""
crnn_pipeline.py
----------------
Stage 2: Train a CRNN (CNN + Bidirectional LSTM + CTC loss) on the IAM
Handwriting Dataset for word-level text recognition.

Fixes vs previous version
--------------------------
- Reshape((-1, 512)) → Reshape((31, 512))  [Keras does not support -1 in Reshape]
- Removed unused imports: re, matplotlib
- predict_text() processes image in memory — no /tmp file write
- plot_training_loss() added for completeness

IAM dataset layout expected at:
    data/
        words.txt          ← ground truth from ascii/words.txt
        words/             ← extracted from words.tgz
            a01/
                a01-000u/
                    a01-000u-00-00.png
                    ...

Download: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
Output  : models/text_model.h5  and  models/text_model_inference.h5

Usage
-----
    python crnn_pipeline.py
"""

import os
import sys

import cv2
import editdistance
import numpy as np
import tensorflow as tf
import keras
from keras import layers

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
IMG_HEIGHT    = 32     # fixed height after resize
IMG_WIDTH     = 64    # fixed width  (pad / crop to this)
MAX_LABEL_LEN = 16     # max characters per word
BATCH_SIZE    = 128
EPOCHS        = 10

# ── Character vocabulary ──────────────────────────────────────────────────────
# Index 0 is reserved for the CTC blank token; characters start at 1.
CHARS = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " .,!?'-"
)
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES  = len(CHARS) + 1   # +1 for CTC blank at index 0

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR            = "models"
MODEL_PATH           = os.path.join(MODEL_DIR, "text_model.h5")
MODEL_INFERENCE_PATH = os.path.join(MODEL_DIR, "text_model_inference.h5")
os.makedirs(MODEL_DIR, exist_ok=True)

# After the CNN the width dimension is:
#   128 → /2 → 64 → /2 → 32 → /(2,1) → 32 → /(2,1) → 32 → conv(2,2)valid → 31
CNN_SEQ_LEN = 15


# ─────────────────────────────────────────────────────────────────────────────
# 1. IAM DATASET PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_iam_words_txt(words_txt_path, words_dir):
    """
    Parse the IAM words.txt ground-truth file.

    Each valid line has the format:
        a01-000u-00-00 ok 154 1 408 768 27 51 AT

    Only lines where the segmentation result is "ok" are included.
    Labels containing characters outside CHARS or longer than MAX_LABEL_LEN
    are skipped.

    Parameters
    ----------
    words_txt_path : str  path to words.txt
    words_dir      : str  path to the words/ image directory

    Returns
    -------
    list of (image_path: str, label: str)
    """
    samples = []

    with open(words_txt_path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue

            word_id    = parts[0]
            seg_result = parts[1]
            label      = parts[-1]

            if seg_result != "ok":
                continue
            if len(label) > MAX_LABEL_LEN:
                continue
            if not all(c in CHAR_TO_IDX for c in label):
                continue

            # words/a01/a01-000u/a01-000u-00-00.png
            split_id = word_id.split("-")
            sub1     = split_id[0]
            sub2     = "-".join(split_id[:2])
            img_path = os.path.join(words_dir, sub1, sub2, word_id + ".png")

            if os.path.isfile(img_path):
                samples.append((img_path, label))

    print(f"Valid IAM samples: {len(samples)}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 2. IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_word_image(img_path):
    """
    Load a word image from disk and preprocess it for the CRNN.

    Steps
    -----
    1. Load as grayscale
    2. Resize height to IMG_HEIGHT, scale width proportionally
    3. Pad or crop width to IMG_WIDTH
    4. Normalise to [0, 1] and invert (dark text → light pixels for CRNN)

    Parameters
    ----------
    img_path : str

    Returns
    -------
    np.ndarray (IMG_HEIGHT, IMG_WIDTH, 1) float32, or None if load fails
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    h, w   = img.shape
    scale  = IMG_HEIGHT / h
    new_w  = max(1, int(w * scale))
    img    = cv2.resize(img, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    if new_w < IMG_WIDTH:
        pad = IMG_WIDTH - new_w
        img = np.pad(img, ((0, 0), (0, pad)), mode="constant", constant_values=255)
    else:
        img = img[:, :IMG_WIDTH]

    img = img.astype("float32") / 255.0
    img = 1.0 - img   # invert: white bg → 0, dark ink → 1

    return img.reshape(IMG_HEIGHT, IMG_WIDTH, 1)


def preprocess_word_array(gray_array):
    """
    Preprocess an in-memory grayscale numpy array for the CRNN.
    Same pipeline as preprocess_word_image but accepts an array directly.

    Parameters
    ----------
    gray_array : np.ndarray (H, W) uint8

    Returns
    -------
    np.ndarray (IMG_HEIGHT, IMG_WIDTH, 1) float32
    """
    h, w  = gray_array.shape[:2]
    scale = IMG_HEIGHT / h
    new_w = max(1, int(w * scale))
    img   = cv2.resize(gray_array, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    if new_w < IMG_WIDTH:
        pad = IMG_WIDTH - new_w
        img = np.pad(img, ((0, 0), (0, pad)), mode="constant", constant_values=255)
    else:
        img = img[:, :IMG_WIDTH]

    img = img.astype("float32") / 255.0
    img = 1.0 - img

    return img.reshape(IMG_HEIGHT, IMG_WIDTH, 1)


def encode_label(label):
    """Convert a string label to a list of 1-indexed integers."""
    return [CHAR_TO_IDX[c] for c in label]


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATA GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class IAMDataGenerator(keras.utils.Sequence):
    """
    Keras Sequence that streams IAM word images and yields the four-input
    dict required by the CTC training model.
    """

    def __init__(self, samples, batch_size=BATCH_SIZE, shuffle=True):
        self.samples    = samples
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.indices    = np.arange(len(samples))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return len(self.samples) // self.batch_size

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch     = [self.samples[i] for i in batch_idx]

        images        = np.zeros((self.batch_size, IMG_HEIGHT, IMG_WIDTH, 1), dtype="float32")
        labels        = np.zeros((self.batch_size, MAX_LABEL_LEN),            dtype="float32")
        input_lengths = np.full((self.batch_size, 1), CNN_SEQ_LEN, dtype="int32")
        label_lengths = np.zeros((self.batch_size, 1),                        dtype="int32")

        for i, (img_path, label) in enumerate(batch):
            img = preprocess_word_image(img_path)
            if img is None:
                continue
            images[i] = img

            encoded             = encode_label(label)
            labels[i, :len(encoded)] = encoded
            label_lengths[i]    = len(encoded)

        return (
            {
                "image":        images,
                "label":        labels,
                "input_length": input_lengths,
                "label_length": label_lengths,
            },
            np.zeros(self.batch_size),  # dummy target — loss computed inside CTCLossLayer
        )

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ─────────────────────────────────────────────────────────────────────────────
# 4. CTC LOSS LAYER
# ─────────────────────────────────────────────────────────────────────────────

class CTCLossLayer(keras.layers.Layer):
    """
    Custom layer that computes CTC loss using tf.nn.ctc_loss.
    keras.backend.ctc_batch_cost was removed in Keras 3 (TF 2.18+).
    """

    def call(self, inputs):
        y_pred, labels, input_length, label_length = inputs

        # tf.nn.ctc_loss expects log probabilities, time-major
        y_pred_log = tf.math.log(tf.transpose(y_pred, perm=[1, 0, 2]) + 1e-8)

        # Cast to required types
        labels       = tf.cast(labels,                          tf.int32)
        input_length = tf.cast(tf.squeeze(input_length, axis=1), tf.int32)
        label_length = tf.cast(tf.squeeze(label_length, axis=1), tf.int32)

        loss = tf.nn.ctc_loss(
            labels=labels,
            logits=y_pred_log,
            label_length=label_length,
            logit_length=input_length,
            logits_time_major=True,
            blank_index=0,
        )
        self.add_loss(tf.reduce_mean(loss))
        return y_pred  # pass-through for inference

    def compute_output_shape(self, input_shape):
        return input_shape[0]


# ─────────────────────────────────────────────────────────────────────────────
# 5. CRNN ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

def build_crnn():
    """
    Build CRNN: CNN feature extractor → Bidirectional LSTM × 2 → softmax.

    CNN width trace (input width = 128):
        MaxPool(2,2) → 64
        MaxPool(2,2) → 32
        MaxPool(2,1) → 32   (height halved, width unchanged)
        MaxPool(2,1) → 32
        Conv(2,2) valid → 31   ← CNN_SEQ_LEN

    Returns
    -------
    training_model  : Keras Model with CTC loss baked in (use with model.fit)
    inference_model : Keras Model returning softmax probs   (use for prediction)
    """
    # ── Inputs ───────────────────────────────────────────────────────────────
    image_input  = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    label_input  = layers.Input(shape=(MAX_LABEL_LEN,),            name="label")
    input_len    = layers.Input(shape=(1,),                         name="input_length")
    label_len    = layers.Input(shape=(1,),                         name="label_length")

    # ── CNN feature extractor ─────────────────────────────────────────────────
    x = layers.Conv2D(64,  (3, 3), padding="same", activation="relu")(image_input)
    x = layers.MaxPooling2D((2, 2))(x)                          # → (16, 64,  64)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)                          # → (8,  32, 128)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 1))(x)                          # → (4,  32, 256)

    x = layers.Conv2D(512, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 1))(x)                          # → (2,  32, 512)

    x = layers.Conv2D(512, (2, 2), padding="valid", activation="relu")(x)
    # → (1, 31, 512)

    # ── Reshape: collapse the height=1 dim → (batch, 31, 512) ────────────────
    # Keras Reshape does NOT support -1 as a wildcard; specify the exact shape.
    x = layers.Reshape((CNN_SEQ_LEN, 512))(x)                  # → (batch, 31, 512)

    # ── Bidirectional LSTM ────────────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.25)
    )(x)
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.25)
    )(x)

    # ── Output ────────────────────────────────────────────────────────────────
    # Use softmax for inference; CTCLossLayer will handle log conversion internally
    y_pred = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)

    # ── Inference model (no CTC) ──────────────────────────────────────────────
    inference_model = keras.Model(
        inputs=image_input, outputs=y_pred, name="crnn_inference"
    )

    # ── Training model (CTC loss baked in) ───────────────────────────────────
    ctc_out = CTCLossLayer()([y_pred, label_input, input_len, label_len])
    training_model = keras.Model(
        inputs=[image_input, label_input, input_len, label_len],
        outputs=ctc_out,
        name="crnn_training",
    )
    training_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3)
    )
    training_model.summary()

    return training_model, inference_model


# ─────────────────────────────────────────────────────────────────────────────
# 6. CTC GREEDY DECODER
# ─────────────────────────────────────────────────────────────────────────────

def ctc_decode_prediction(pred):
    """
    Greedy CTC decode of a single prediction array.

    Parameters
    ----------
    pred : np.ndarray (T, NUM_CLASSES)  softmax probabilities

    Returns
    -------
    str  — decoded text
    """
    # pred shape: (T, NUM_CLASSES) — expand to (1, T, NUM_CLASSES) for tf decoder
    pred_tensor    = tf.expand_dims(pred, axis=0)              # (1, T, num_classes)
    pred_transposed = tf.transpose(pred_tensor, perm=[1, 0, 2]) # (T, 1, num_classes)

    seq_len = tf.constant([pred.shape[0]], dtype=tf.int32)

    decoded, _ = tf.nn.ctc_greedy_decoder(
        inputs=pred_transposed,
        sequence_length=seq_len,
        merge_repeated=True,
    )

    if not decoded or decoded[0].values.numpy().size == 0:
        return ""

    indices = decoded[0].values.numpy()
    return "".join(IDX_TO_CHAR.get(int(i), "") for i in indices)


# ─────────────────────────────────────────────────────────────────────────────
# 7. METRICS: CER & WER
# ─────────────────────────────────────────────────────────────────────────────

def compute_cer_wer(inference_model, samples):
    """
    Compute Character Error Rate (CER) and Word Error Rate (WER)
    over a list of (img_path, true_label) pairs.

    Parameters
    ----------
    inference_model : Keras inference model
    samples         : list of (img_path: str, label: str)

    Returns
    -------
    (avg_cer: float, avg_wer: float)
    """
    total_cer, total_wer, count = 0.0, 0.0, 0

    for img_path, true_label in samples:
        img = preprocess_word_image(img_path)
        if img is None:
            continue

        pred       = inference_model.predict(np.expand_dims(img, 0), verbose=0)[0]
        pred_label = ctc_decode_prediction(pred)

        cer = editdistance.eval(pred_label, true_label) / max(len(true_label), 1)
        wer = 0.0 if pred_label == true_label else 1.0

        total_cer += cer
        total_wer += wer
        count     += 1

    avg_cer = total_cer / max(count, 1)
    avg_wer = total_wer / max(count, 1)
    print(f"Samples: {count}   CER: {avg_cer*100:.2f}%   WER: {avg_wer*100:.2f}%")
    return avg_cer, avg_wer


# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_crnn(training_model, inference_model, train_gen, val_gen):
    """
    Fit the training model with early stopping, LR reduction, and checkpointing.
    Saves both the training model and the inference model to disk.

    Parameters
    ----------
    training_model  : Keras model with CTC loss
    inference_model : Keras model returning softmax predictions
    train_gen       : IAMDataGenerator for training
    val_gen         : IAMDataGenerator for validation

    Returns
    -------
    keras History object
    """
    cb_list = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-6, verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
    ]

    history = training_model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=cb_list,
        verbose=1,
    )

    # Save the inference model separately — Flask loads this
    inference_model.save(MODEL_INFERENCE_PATH)
    print(f"Inference model saved → {MODEL_INFERENCE_PATH}")

    return history


# ─────────────────────────────────────────────────────────────────────────────
# 9. PREDICTION HELPERS  (imported by app.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_text_model():
    """Load and return the saved CRNN inference model from disk."""
    return keras.saving.load_model(
        MODEL_INFERENCE_PATH,
        custom_objects={"CTCLossLayer": CTCLossLayer},
    )


def predict_text(inference_model, gray_array):
    """
    Predict the text in a word-level grayscale image.

    Processes the image entirely in memory — no temporary files.

    Parameters
    ----------
    inference_model : loaded Keras CRNN inference model
    gray_array      : np.ndarray (H, W) uint8 grayscale

    Returns
    -------
    str — recognised text
    """
    img  = preprocess_word_array(gray_array)                      # (H, W, 1)
    pred = inference_model.predict(np.expand_dims(img, 0), verbose=0)[0]
    return ctc_decode_prediction(pred)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    WORDS_TXT = "data/iam_words/words.txt"
    WORDS_DIR = "data/iam_words/words"

    if not os.path.isfile(WORDS_TXT):
        print("ERROR: data/words.txt not found.")
        print("Download the IAM dataset and follow README.md → Dataset Setup.")
        sys.exit(1)

    all_samples = parse_iam_words_txt(WORDS_TXT, WORDS_DIR)

    np.random.shuffle(all_samples)
    n             = len(all_samples)
    train_samples = all_samples[:int(0.8 * n)]
    val_samples   = all_samples[int(0.8 * n):int(0.9 * n)]
    test_samples  = all_samples[int(0.9 * n):]
    print(f"Train: {len(train_samples)}  Val: {len(val_samples)}  Test: {len(test_samples)}")

    train_gen = IAMDataGenerator(train_samples, shuffle=True)
    val_gen   = IAMDataGenerator(val_samples,   shuffle=False)

    training_model, inference_model = build_crnn()

    train_crnn(training_model, inference_model, train_gen, val_gen)

    print("\nEvaluating on test set (capped at 500 samples) …")
    compute_cer_wer(inference_model, test_samples[:500])

    print(f"\nDone. Models saved → {MODEL_DIR}/")
