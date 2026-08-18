"""
ocr_engine.py
-------------
Extracts raw text from the preprocessed answer-sheet image.

Design notes (read this before the viva):
    * Full handwritten *word* recognition is a hard research problem.
      For this prototype we use Tesseract OCR (with its LSTM engine)
      as a practical, "good enough for a demo" full-page text extractor.
    * A *separate* module (recognition/char_recognizer.py) demonstrates
      isolated handwritten character/numeral recognition trained on
      MNIST/EMNIST, which is shown side-by-side in the UI so the two
      techniques are not conflated.
    * If Tesseract is not installed on the demo machine (common when a
      student runs this without setting up the OS binary), OCR falls
      back to DEMO_MODE and returns a clearly-labelled canned transcript
      so the rest of the pipeline can still be demonstrated end-to-end.
"""
import os
import shutil

TESSERACT_AVAILABLE = shutil.which("tesseract") is not None

try:
    import pytesseract
    from PIL import Image
    PYTESSERACT_IMPORTED = True
except ImportError:
    PYTESSERACT_IMPORTED = False


class OCRResult:
    def __init__(self, text: str, engine: str, confidence: float, demo_mode: bool, warning: str = None):
        self.text = text
        self.engine = engine
        self.confidence = confidence
        self.demo_mode = demo_mode
        self.warning = warning

    def to_dict(self):
        return {
            "text": self.text,
            "engine": self.engine,
            "confidence": self.confidence,
            "demo_mode": self.demo_mode,
            "warning": self.warning,
        }


DEMO_FALLBACK_TEXT = """Q1. The process by which green plants prepare their own food is
called photosynthesis. It takes place in chloroplast using sunlight,
water and carbon dioxide. Oxygen is released as a by product.

Q2. Newtons second law states that force equals mass multiplied by
acceleration, F = m x a. It explains how the velocity of an object
changes when it is subjected to an external force.

Q3. 25 + 37 = 62
"""


def run_ocr(image_path: str, lang: str = "eng") -> OCRResult:
    """
    Run OCR on `image_path`. Returns an OCRResult. Never raises for a
    missing Tesseract install - it degrades gracefully into demo mode
    so the pipeline stays runnable everywhere.
    """
    if not os.path.exists(image_path):
        return OCRResult("", "none", 0.0, True, warning="Image file not found.")

    if not PYTESSERACT_IMPORTED:
        return OCRResult(
            DEMO_FALLBACK_TEXT.strip(),
            engine="demo-fallback",
            confidence=0.0,
            demo_mode=True,
            warning=(
                "pytesseract/Pillow not installed - showing sample OCR output. "
                "Run `pip install pytesseract pillow` and install the Tesseract "
                "binary to enable real OCR."
            ),
        )

    if not TESSERACT_AVAILABLE:
        return OCRResult(
            DEMO_FALLBACK_TEXT.strip(),
            engine="demo-fallback",
            confidence=0.0,
            demo_mode=True,
            warning=(
                "Tesseract binary not found on this machine - showing sample "
                "OCR output. Install it (see README) to enable real OCR."
            ),
        )

    try:
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image, lang=lang)

        # Average word confidence from Tesseract's TSV output, if available
        try:
            data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
            confs = [int(c) for c in data.get("conf", []) if str(c).lstrip("-").isdigit() and int(c) >= 0]
            avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
        except Exception:
            avg_conf = 0.0

        if not text.strip():
            return OCRResult(
                "",
                engine="tesseract",
                confidence=avg_conf,
                demo_mode=False,
                warning="OCR ran but returned no text. Try a clearer image.",
            )

        return OCRResult(text.strip(), engine="tesseract", confidence=avg_conf, demo_mode=False)

    except Exception as exc:  # pragma: no cover - defensive, real OCR failures vary a lot
        return OCRResult(
            DEMO_FALLBACK_TEXT.strip(),
            engine="demo-fallback",
            confidence=0.0,
            demo_mode=True,
            warning=f"OCR failed ({exc}). Showing sample output instead.",
        )
