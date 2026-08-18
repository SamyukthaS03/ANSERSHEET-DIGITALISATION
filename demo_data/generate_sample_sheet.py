"""
generate_sample_sheet.py
-------------------------
Creates demo_data/sample_answer_sheet.png - a synthetic "scanned answer
sheet" used by the offline demo mode (/api/demo/load).

NOTE: this renders PRINTED text with slight noise/rotation to emulate a
photographed page - it is a stand-in for a real handwritten scan so the
demo works with zero external assets. It is not a claim that the OCR
engine "recognises handwriting perfectly" - the README and UI are
explicit that this is a synthetic sample.

Run:
    python demo_data/generate_sample_sheet.py
"""
import os
import random

from PIL import Image, ImageDraw, ImageFont

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_answer_sheet.png")

TEXT = """Name: Demo Student        Reg No: DEMO-001

Q1. What is photosynthesis?
Photosynthesis is the process by which green
plants use sunlight, water and carbon dioxide
to prepare their own food. Oxygen is released
as a by-product during this process.

Q2. State Newtons second law of motion.
Newtons second law states that force equals
mass multiplied by acceleration, F = m x a.

Q3. What is 25 + 37?
25 + 37 = 62
"""


def _load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    random.seed(7)
    width, height = 900, 1100
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    font = _load_font(26)

    # light paper texture / speckle noise to emulate a scanned page
    for _ in range(1200):
        x, y = random.randint(0, width - 1), random.randint(0, height - 1)
        draw.point((x, y), fill=random.randint(200, 240))

    # margin rule lines like ruled notebook paper
    for y in range(140, height - 40, 42):
        draw.line([(60, y), (width - 60, y)], fill=210, width=1)

    y_cursor = 60
    for line in TEXT.split("\n"):
        draw.text((70, y_cursor), line, font=font, fill=20)
        y_cursor += 42

    # slight rotation to emulate a photographed (not perfectly flat) page
    img = img.rotate(1.3, expand=True, fillcolor=245)
    img.save(OUT_PATH)
    print(f"Saved sample sheet to {OUT_PATH}")


if __name__ == "__main__":
    main()
