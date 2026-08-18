"""
text_cleaning.py
-----------------
Light-weight cleanup of raw OCR text before it is split into
question-wise answers and scored. Deliberately simple, rule-based
corrections - no ML - so behaviour is transparent and easy to explain
in a viva.
"""
import re

# A handful of very common OCR confusions worth auto-correcting in a
# school-answer-sheet context. This list is intentionally small and
# conservative to avoid silently mangling correct text.
_COMMON_FIXES = [
    (r"\bl\b", "I"),          # lone lowercase l -> I (common in printed OCR of caps)
    (r"\b0f\b", "of"),
    (r"\bteh\b", "the"),
    (r"\bnad\b", "and"),
    (r"(?<=\d),(?=\d)", "."),  # OCR sometimes reads decimal points as commas: 3,14 -> 3.14
]


def clean_text(raw_text: str) -> str:
    """Remove junk characters and apply common OCR-error fixes, while
    preserving numbers, equations, and list structure."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip stray non-printable / control characters but KEEP standard
    # punctuation, math symbols (+ - * / = . , % ( )) and newlines.
    text = re.sub(r"[^\x20-\x7E\n]", "", text)

    # Collapse excessive whitespace, but keep single newlines (structure)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    for pattern, replacement in _COMMON_FIXES:
        text = re.sub(pattern, replacement, text)

    return text.strip()


def segment_into_questions(cleaned_text: str) -> list:
    """
    Split a cleaned answer-sheet transcript into question-wise chunks.

    Heuristic: look for lines that start with a question marker such as
    "Q1", "Q1.", "1)", "1.", "Ans1" etc. Everything up to the next
    marker (or end of text) is treated as that question's answer.
    Falls back to a single block if no markers are detected, so the
    rest of the pipeline still has something to evaluate.
    """
    if not cleaned_text:
        return []

    marker_pattern = re.compile(
        r"^\s*(?:Q(?:uestion)?\.?\s*#?(\d{1,2})|(\d{1,2})[\).])\s*",
        re.IGNORECASE,
    )

    lines = cleaned_text.split("\n")
    chunks = []
    current_number = None
    current_lines = []

    def flush():
        if current_number is not None and current_lines:
            chunks.append({
                "q_number": current_number,
                "answer_text": "\n".join(current_lines).strip(),
            })

    for line in lines:
        match = marker_pattern.match(line)
        if match:
            flush()
            current_number = int(match.group(1) or match.group(2))
            remainder = line[match.end():].strip()
            current_lines = [remainder] if remainder else []
        else:
            if current_number is None:
                continue  # skip preamble before the first detected question
            current_lines.append(line)

    flush()

    if not chunks:
        # No markers found - treat the whole transcript as a single answer
        chunks = [{"q_number": 1, "answer_text": cleaned_text.strip()}]

    return chunks
