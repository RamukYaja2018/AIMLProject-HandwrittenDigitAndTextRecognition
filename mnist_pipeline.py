"""
mnist_pipeline.py
-----------------
Stage 1: Train a CNN on MNIST to recognise handwritten digits 0-9.
Target : >= 99% test accuracy.
Output : models/digit_model.h5

Usage
-----
    python mnist_pipeline.py
"""

import os

import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on headless Linux
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import keras
from sklearn.metrics import classification_report, confusion_matrix
from keras import callbacks, layers, models
from keras.src.legacy.preprocessing.image import ImageDataGenerator

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "digit_model.h5")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess_mnist():
    """
    Download MNIST via Keras (cached after first run), reshape to
    (N, 28, 28, 1) float32 in [0, 1], and one-hot-encode labels.

    Returns
    -------
    (x_train, y_train), (x_test, y_test)
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test  = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    y_train = keras.utils.to_categorical(y_train, 10)
    y_test  = keras.utils.to_categorical(y_test,  10)

    print(f"Train: {x_train.shape}  Test: {x_test.shape}")
    return (x_train, y_train), (x_test, y_test)


def opencv_preprocess(gray_array):
    """
    Apply OpenCV preprocessing to a raw real-world digit image.

    Accepts a uint8 grayscale numpy array of any size.
    Returns a (28, 28, 1) float32 array ready for the digit CNN.

    Steps
    -----
    1. Resize to 28 × 28
    2. Gaussian blur to suppress noise
    3. Adaptive threshold → binary (white digit on black background)
    4. Normalise to [0, 1]

    Parameters
    ----------
    gray_array : np.ndarray (H, W) uint8 grayscale

    Returns
    -------
    np.ndarray (28, 28, 1) float32
    """
    img = cv2.resize(gray_array, (28, 28), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,   # white digit on black bg (MNIST convention)
        blockSize=11, C=2,
    )
    img = img.astype("float32") / 255.0
    return img.reshape(28, 28, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

def build_digit_model():
    """
    CNN with 3 convolutional blocks (Conv2D + BatchNorm + MaxPool + Dropout)
    followed by 2 dense layers.

    Returns
    -------
    Compiled tf.keras.Model
    """
    model = models.Sequential([
        # ── Block 1 ──────────────────────────────────────────────────────────
        layers.Conv2D(32, (3, 3), padding="same", input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── Block 2 ──────────────────────────────────────────────────────────
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── Block 3 ──────────────────────────────────────────────────────────
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── Dense head ───────────────────────────────────────────────────────
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ], name="digit_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATA AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def build_augmentor():
    """
    ImageDataGenerator with rotation ±10°, width/height shift ±10%, zoom ±10%.
    """
    return ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        fill_mode="nearest",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(model, x_train, y_train, x_test, y_test):
    """
    Train with augmentation, early stopping, LR reduction, and checkpointing.

    Parameters
    ----------
    model               : compiled Keras model
    x_train, y_train    : training data
    x_test,  y_test     : validation / test data

    Returns
    -------
    keras History object
    """
    augmentor = build_augmentor()

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        augmentor.flow(x_train, y_train, batch_size=128),
        epochs=30,
        validation_data=(x_test, y_test),
        callbacks=cb_list,
        verbose=1,
    )
    return history


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_and_report(model, x_test, y_test):
    """
    Print overall accuracy, per-class precision/recall/F1,
    and save the confusion matrix to confusion_matrix_mnist.png.
    """
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n{'='*50}")
    print(f"Test Accuracy : {acc * 100:.2f}%")
    print(f"Test Loss     : {loss:.4f}")
    print(f"{'='*50}\n")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("Classification Report:")
    print(classification_report(
        y_true, y_pred, target_names=[str(i) for i in range(10)]
    ))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=range(10), yticklabels=range(10),
    )
    plt.title("Confusion Matrix — MNIST Digit CNN")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig("confusion_matrix_mnist.png", dpi=150)
    plt.close()
    print("Saved: confusion_matrix_mnist.png")


def plot_training_history(history):
    """Save accuracy and loss learning curves to training_history_mnist.png."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_history_mnist.png", dpi=150)
    plt.close()
    print("Saved: training_history_mnist.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. PREDICTION HELPER  (imported by app.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_digit_model():
    """Load and return the saved digit CNN from disk."""
    return keras.saving.load_model(MODEL_PATH)


def predict_digit(model, gray_array):
    """
    Predict the digit in a raw grayscale image.

    Applies opencv_preprocess internally — do NOT pass a pre-processed array.

    Parameters
    ----------
    model      : loaded Keras digit model
    gray_array : np.ndarray (H, W) uint8 grayscale — any resolution

    Returns
    -------
    digit      : int  0–9
    confidence : float  0.0–1.0
    """
    processed = opencv_preprocess(gray_array)               # → (28, 28, 1)
    batch     = np.expand_dims(processed, axis=0)           # → (1, 28, 28, 1)
    probs     = model.predict(batch, verbose=0)[0]          # → (10,)
    digit     = int(np.argmax(probs))
    return digit, float(probs[digit])


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading MNIST …")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_mnist()

    print("Building model …")
    model = build_digit_model()

    print("Training …")
    history = train(model, x_train, y_train, x_test, y_test)

    print("Evaluating …")
    evaluate_and_report(model, x_test, y_test)
    plot_training_history(history)

    print(f"\nDone. Model saved → {MODEL_PATH}")
