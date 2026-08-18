"""
image_preprocessing.py
-----------------------
Basic preprocessing pipeline for scanned / photographed answer sheets.

Steps:
    1. Grayscale conversion
    2. Noise reduction (denoising)
    3. Adaptive thresholding / binarisation
    4. Contrast enhancement
    5. Basic deskew + crop to the largest document-like contour

This is intentionally simple (no deep-learning document detector) so it
runs fast on a laptop with only OpenCV installed. It is modular: a more
advanced preprocessor can replace this file without touching the rest
of the pipeline, as long as `preprocess_image()` keeps the same signature.
"""
import os
import cv2
import numpy as np


class PreprocessingError(Exception):
    pass


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate skew angle from the largest text blob and rotate to correct it."""
    inverted = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(inverted > 30))
    if coords.shape[0] < 50:
        return gray  # not enough foreground pixels to estimate angle safely

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Ignore tiny / noisy angle estimates - avoids over-rotating clean scans
    if abs(angle) < 0.5 or abs(angle) > 20:
        return gray

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def _crop_to_document(gray: np.ndarray) -> np.ndarray:
    """Find the largest rectangular-ish contour and crop to it (best-effort)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / (gray.shape[0] * gray.shape[1])

    # Only crop if the contour plausibly covers most of the page - avoids
    # accidentally cropping into the answer text on messy backgrounds.
    if area_ratio < 0.35:
        return gray

    x, y, w, h = cv2.boundingRect(largest)
    pad = 8
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    return gray[y0:y1, x0:x1]


def preprocess_image(input_path: str, output_dir: str) -> dict:
    """
    Run the full preprocessing pipeline on `input_path` and write the
    intermediate + final images to `output_dir`.

    Returns a dict of {stage_name: file_path} so the UI can show the
    "before / after" comparison the brief asks for.
    """
    if not os.path.exists(input_path):
        raise PreprocessingError(f"Input file not found: {input_path}")

    image = cv2.imread(input_path)
    if image is None:
        raise PreprocessingError(
            "Could not read image. File may be corrupted or in an unsupported format."
        )

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    outputs = {}

    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_path = os.path.join(output_dir, f"{stem}_1_gray.png")
    cv2.imwrite(gray_path, gray)
    outputs["grayscale"] = gray_path

    # 2. Deskew + crop (best-effort document alignment)
    aligned = _deskew(gray)
    aligned = _crop_to_document(aligned)
    aligned_path = os.path.join(output_dir, f"{stem}_2_aligned.png")
    cv2.imwrite(aligned_path, aligned)
    outputs["aligned"] = aligned_path

    # 3. Noise reduction
    denoised = cv2.fastNlMeansDenoising(aligned, h=10)
    denoised_path = os.path.join(output_dir, f"{stem}_3_denoised.png")
    cv2.imwrite(denoised_path, denoised)
    outputs["denoised"] = denoised_path

    # 4. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    enhanced_path = os.path.join(output_dir, f"{stem}_4_enhanced.png")
    cv2.imwrite(enhanced_path, enhanced)
    outputs["enhanced"] = enhanced_path

    # 5. Adaptive threshold / binarisation - final image used by OCR
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    binary_path = os.path.join(output_dir, f"{stem}_5_binary.png")
    cv2.imwrite(binary_path, binary)
    outputs["binary"] = binary_path

    outputs["final"] = binary_path
    return outputs
