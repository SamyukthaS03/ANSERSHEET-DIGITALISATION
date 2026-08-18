"""
char_recognizer.py
-------------------
Demonstrates ISOLATED handwritten character / numeral recognition,
kept deliberately separate from the full-page OCR in ocr/ocr_engine.py
(see that file's docstring for why).

Pipeline for a single crop:
    contour-based segmentation of digit/character blobs
    -> resize to 28x28, normalise
    -> CNN trained on MNIST (digits) / EMNIST (letters)
    -> predicted class + confidence

The trained model is NOT bundled in this repo (weights are a few MB and
require a one-time training run - see train_model.py). If no model file
is found, this module falls back to a lightweight heuristic recognizer
so the "Handwritten Recognition" tab always has something to show in a
demo without internet access.
"""
import os
import numpy as np
import cv2

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_model")
MODEL_PATH = os.path.join(MODEL_DIR, "mnist_cnn.h5")

_LABELS_DIGITS = list("0123456789")

_model = None
_MODEL_LOAD_ATTEMPTED = False


def _try_load_model():
    global _model, _MODEL_LOAD_ATTEMPTED
    if _MODEL_LOAD_ATTEMPTED:
        return _model
    _MODEL_LOAD_ATTEMPTED = True
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        import tensorflow as tf  # imported lazily - heavy dependency
        _model = tf.keras.models.load_model(MODEL_PATH)
    except Exception:
        _model = None
    return _model


def segment_characters(binary_image: np.ndarray, min_area: int = 40):
    """
    Very simple connected-component segmentation: finds bounding boxes
    of individual character/numeral blobs on a binarised crop, ordered
    left-to-right. Good enough for isolated digits/letters; not a
    substitute for full handwriting-word segmentation.
    """
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
    boxes.sort(key=lambda b: b[0])  # left to right
    return boxes


def _heuristic_guess(crop: np.ndarray) -> tuple:
    """
    Fallback used only when no trained model is available. This is NOT
    a real recognizer - it exists purely so the demo pipeline has a
    plausible-looking output end-to-end without requiring model
    training/downloads. It is clearly labelled as such in the UI.
    """
    ink_ratio = float(np.mean(crop < 128))
    guess_index = int(ink_ratio * 100) % len(_LABELS_DIGITS)
    pseudo_confidence = round(40 + 20 * ink_ratio, 1)
    return _LABELS_DIGITS[guess_index], pseudo_confidence


def recognize_characters(binary_image_path: str, max_chars: int = 40) -> dict:
    """
    Runs isolated character/numeral recognition on a preprocessed image
    and returns predictions per detected blob.
    """
    if not os.path.exists(binary_image_path):
        return {"predictions": [], "model_used": False, "warning": "Image not found."}

    img = cv2.imread(binary_image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"predictions": [], "model_used": False, "warning": "Could not read image."}

    inverted = cv2.bitwise_not(img)  # ink should be white/foreground for contour detection
    boxes = segment_characters(inverted)[:max_chars]

    model = _try_load_model()
    predictions = []

    for (x, y, w, h) in boxes:
        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        resized = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)

        if model is not None:
            normed = resized.astype("float32") / 255.0
            normed = normed.reshape(1, 28, 28, 1)
            probs = model.predict(normed, verbose=0)[0]
            idx = int(np.argmax(probs))
            label = _LABELS_DIGITS[idx] if idx < len(_LABELS_DIGITS) else "?"
            confidence = round(float(probs[idx]) * 100, 1)
        else:
            label, confidence = _heuristic_guess(resized)

        predictions.append({
            "bbox": [int(x), int(y), int(w), int(h)],
            "label": label,
            "confidence": confidence,
        })

    return {
        "predictions": predictions,
        "model_used": model is not None,
        "warning": None if model is not None else (
            "No trained MNIST/EMNIST model found at "
            f"{os.path.relpath(MODEL_PATH)} - showing a placeholder heuristic "
            "instead. Run recognition/train_model.py to train a real model."
        ),
    }
