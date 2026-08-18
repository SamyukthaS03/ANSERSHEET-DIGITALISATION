# AnswerScript — Handwritten Character & Numeral Recognition Engine for Digitising School Answer Sheets

A working prototype: upload a scanned/photographed answer sheet → preprocess →
OCR / handwriting recognition → clean & segment into question-wise answers →
AI semantic evaluation → **teacher verification (always has final say)** →
digital results + CSV export.

> **Honesty note (read this before demoing):** this is a *college-project
> prototype*, not a production-grade handwriting recognizer. Full
> handwritten-word OCR is a hard, unsolved-in-general research problem.
> The system does **not** claim 100% accuracy anywhere, and every AI
> suggestion is explicitly labelled "AI suggested" and must be confirmed,
> edited, or rejected by a teacher before it becomes a final mark.

---

## 1. System architecture

```
┌────────────┐   ┌────────────────┐   ┌───────────────────┐   ┌──────────────┐
│  Frontend   │──▶│   FastAPI       │──▶│  Processing         │──▶│  SQLite       │
│  (HTML/JS)  │   │   backend       │   │  modules            │   │  database     │
│  Teacher    │◀──│   (REST API)    │◀──│  (preprocess/ocr/    │◀──│  (answers,    │
│  Dashboard  │   │                 │   │   recognition/eval)  │   │   marks, ...) │
└────────────┘   └────────────────┘   └───────────────────┘   └──────────────┘
```

* **Frontend** — plain HTML/CSS/JS single-page dashboard (no build step). Talks
  to the backend over `fetch()`.
* **Backend** — FastAPI serving both the REST API and the static frontend.
* **Processing modules** — plain Python, each independently testable/importable:
  * `preprocessing/` — OpenCV pipeline (grayscale → deskew/crop → denoise → contrast → binarise)
  * `ocr/` — Tesseract-based full-page text extraction, with an offline demo fallback
  * `recognition/` — isolated MNIST/EMNIST-style character & numeral recognizer (separate from full OCR, on purpose — see its docstring)
  * `evaluation/` — text cleaning, question segmentation, and semantic scoring (Sentence-BERT → TF-IDF → difflib, tiered fallback)
* **Database** — SQLite (`database/app.db`), created automatically on first run.

## 2. Complete workflow

```
Answer sheet image/PDF
        │
        ▼
Image preprocessing (OpenCV: grayscale, denoise, threshold, deskew/crop)
        │
        ▼
Handwritten text / numeral recognition
  ├─ Full-page OCR (Tesseract)                — ocr/ocr_engine.py
  └─ Isolated character/numeral demo (CNN)    — recognition/char_recognizer.py
        │
        ▼
Text cleaning & OCR-error correction           — evaluation/text_cleaning.py
        │
        ▼
Answer segmentation (question-wise split)      — evaluation/text_cleaning.py
        │
        ▼
Semantic answer evaluation                     — evaluation/semantic_eval.py
        │
        ▼
Mark generation + explainable reason
        │
        ▼
Feedback generation
        │
        ▼
Teacher verification (accept / edit / reject)  — always overrides AI
        │
        ▼
Digital result storage + CSV export            — SQLite + /api/.../export
```

## 3. Technology stack

| Layer | Choice |
|---|---|
| Frontend | HTML, CSS, vanilla JavaScript |
| Backend | Python 3.10+, FastAPI, Uvicorn |
| Image processing | OpenCV |
| Handwriting/numeral model | TensorFlow/Keras CNN trained on MNIST (extensible to EMNIST) |
| Full-page OCR | Tesseract OCR (`pytesseract`) |
| Semantic evaluation | Sentence-BERT (`sentence-transformers`) → TF-IDF (`scikit-learn`) → `difflib` (stdlib), automatic tiered fallback |
| Database | SQLite |

## 4. Project folder structure

```
project/
├── frontend/                  index.html, style.css, app.js — teacher dashboard
├── backend/
│   ├── app.py                 FastAPI app + all REST endpoints
│   └── database.py            SQLite connection/query helper
├── database/
│   └── schema.sql              table definitions (students, answer_sheets, questions, answers)
├── preprocessing/
│   └── image_preprocessing.py  OpenCV pipeline
├── ocr/
│   └── ocr_engine.py           Tesseract wrapper + offline fallback
├── recognition/
│   ├── char_recognizer.py      isolated digit/character recognizer
│   ├── train_model.py          optional MNIST CNN training script
│   └── saved_model/            trained .h5 model goes here (not bundled)
├── evaluation/
│   ├── text_cleaning.py        cleanup + question segmentation
│   └── semantic_eval.py        similarity scoring + mark/feedback generation
├── demo_data/
│   ├── generate_sample_sheet.py
│   └── sample_answer_sheet.png  bundled demo image (synthetic, printed-text stand-in)
├── uploads/                    uploaded answer sheets land here
├── results/processed/          preprocessed images land here
├── requirements.txt
├── .env.example
└── README.md
```

## 5. Database design

**students** — `id, name, register_number, class_section, created_at`

**answer_sheets** — `id, student_id → students.id, original_filename, original_path,
processed_path, status, raw_ocr_text, is_demo, created_at`
`status` moves: `uploaded → preprocessed → ocr_done → evaluated → verified`

**questions** — `id, sheet_id → answer_sheets.id, q_number, question_text,
expected_answer, max_marks` — entered by the teacher per sheet.

**answers** — `id, question_id → questions.id, ocr_text, cleaned_text, ai_mark,
ai_similarity, ai_reason, ai_feedback, final_mark, final_feedback,
teacher_status, updated_at`
`teacher_status`: `pending → accepted | rejected | edited`. **`final_mark` is
what counts** — it is only ever set by a teacher action.

---

## 6. Installation

```bash
# 1. Create the project folder and copy in all files from this deliverable
cd project

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt
```

### Install the Tesseract OCR binary (required for real OCR)

`pytesseract` is only a *wrapper* — the OCR engine itself must be installed
separately:

* **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
* **macOS (Homebrew):** `brew install tesseract`
* **Windows:** install from https://github.com/UB-Mannheim/tesseract/wiki and
  add it to your PATH.

If Tesseract isn't installed, the app **does not crash** — the OCR step
automatically switches to a clearly-labelled demo/fallback transcript so you
can still show the rest of the pipeline.

### Optional: better semantic evaluation

`pip install sentence-transformers` for Sentence-BERT quality (needs a
~90MB model download the first time, requires internet once). Without it,
the app automatically uses TF-IDF (`scikit-learn`) or, as a last resort,
Python's built-in `difflib` — no code changes needed, and no internet
required.

### Optional: train the digit recognizer

```bash
python recognition/train_model.py
```
Needs internet (downloads MNIST) and TensorFlow, takes a few minutes on
CPU. Without running this, the "isolated character recognition" demo panel
uses a placeholder heuristic (clearly labelled as such in the UI) instead of
a trained CNN.

## 7. Dataset setup

* **MNIST** — downloaded automatically by `recognition/train_model.py` via
  `tensorflow.keras.datasets.mnist`.
* **EMNIST** (letters, for full alphanumeric coverage) — install the `emnist`
  pip package and swap the data-loading section of `train_model.py`; the
  training loop itself does not need to change.
* **Sample answer sheet** — already bundled at
  `demo_data/sample_answer_sheet.png` (regenerate with
  `python demo_data/generate_sample_sheet.py`). It's a synthetic,
  printed-text stand-in for a handwritten scan, used purely so the demo
  works without needing a real scanned document.

## 8. How to run the project

```bash
# from the project/ root, with the virtual environment active
uvicorn backend.app:app --reload --port 8000
```

Then open **http://localhost:8000** in a browser. The FastAPI app serves
the frontend directly — no separate frontend server needed.

## 9. How to test it

1. Click **"Run Offline Demo"** in the sidebar — this loads a sample
   student, sample sheet, sample questions, and runs the entire pipeline
   automatically (no upload, no internet, no API key needed).
2. Or, manually:
   * Go to **Upload Sheet** → enter student details → save → upload a JPG/PNG
     of a handwritten page → run **Preprocess** → **OCR**.
   * Go to **Questions & Key** → add each question, its expected answer, and
     max marks → click **Run AI evaluation**.
   * Go to **Teacher Review** → check each AI suggestion, then **Accept**,
     **Reject**, or **edit the mark/feedback** directly.
   * Go to **Final Results** → see totals/percentage → **Export CSV**.

You can also exercise the API directly, e.g.:
```bash
curl -X POST http://localhost:8000/api/demo/load
curl http://localhost:8000/api/sheets/1/results
```
FastAPI's interactive docs are available at **http://localhost:8000/docs**.

## 10. Sample input and expected output

**Input:** the bundled `demo_data/sample_answer_sheet.png` (a page with 3
answers: photosynthesis definition, Newton's second law, and `25 + 37`).

**Expected output (offline demo):**
* Preprocessed grayscale/binarised image shown next to the original.
* OCR transcript close to the source text (small transcription noise is
  normal and expected — that's realistic OCR behaviour, not a bug).
* 3 question cards in Teacher Review, each with an AI-suggested mark (0 to
  max marks), a one-line explanation naming matched/missing key ideas, and
  short feedback text.
* After accepting/editing all three, Final Results shows a total out of 12
  marks with a percentage, and CSV export produces a row per question plus
  a totals row.

## 11. How to demonstrate this in a college viva

1. **Start with the workflow diagram** (section 2) — examiners like seeing
   the pipeline before the code.
2. **Run the offline demo button first** — guarantees a working end-to-end
   showcase even with no Wi-Fi in the exam hall.
3. **Show the before/after preprocessing images** — visually convincing and
   easy to explain (grayscale → deskew → denoise → threshold).
4. **Point out the two separate recognition paths** — full-page OCR vs. the
   isolated MNIST/EMNIST character demo — and explain *why* they're kept
   separate (word-level handwriting recognition is a much harder problem
   than isolated digit classification; conflating them would overstate what
   the system does).
5. **Open Teacher Review and actually reject/edit an AI mark** — this is
   your strongest talking point: the system is teacher-in-the-loop by
   design, and the AI mark is a *suggestion*, never the final grade.
6. **Show the tiered-fallback design** in `evaluation/semantic_eval.py` and
   `ocr/ocr_engine.py` — a good engineering talking point: the system
   degrades gracefully instead of crashing when an optional dependency or
   the internet isn't available.
7. **Export the CSV** as your closing beat — a tangible institutional
   artifact (digital result storage).

## 12. Possible future enhancements

* Real handwritten *word*-level recognition (e.g. a CRNN/Transformer OCR
  model fine-tuned on handwriting datasets such as IAM), replacing the
  Tesseract full-page step for handwriting-specific accuracy.
* EMNIST-based full alphanumeric isolated-character model (currently
  digits-only in the bundled trainer).
* Robust document-boundary detection (four-corner homography) for photos
  taken at an angle, instead of the current best-effort contour crop.
* Multi-page PDF support (via `pdf2image` + `poppler`) for full booklets.
* User accounts / authentication for multiple teachers, and per-class
  question banks reusable across sheets.
* Confidence-based routing: auto-flag low-OCR-confidence or low-similarity
  answers for priority teacher review.
* Plagiarism / answer-similarity cross-checks between students on the same
  question.
* Export to school-standard formats (e.g. mark-sheet templates, LMS
  integration) in addition to CSV.

---

## Handling of invalid files / failures (built in)

* Unsupported file types are rejected with a clear error (`400`).
* Empty/corrupted uploads are rejected before they reach processing.
* If OpenCV can't read an image, preprocessing raises a clear, catchable
  error shown in the UI banner instead of a silent crash.
* If Tesseract (binary or Python package) is missing, OCR degrades to a
  labelled demo transcript rather than failing the whole pipeline.
* If no trained MNIST/EMNIST model is present, the character-recognition
  demo panel clearly labels its output as a placeholder heuristic.
* Evaluation always tells you which similarity engine it actually used
  (Sentence-BERT / TF-IDF / difflib) so results are never presented as more
  sophisticated than they are.

## Security notes

* No API keys are hard-coded anywhere. `.env.example` shows where any future
  external API key would go (via environment variables only).
* CORS is left open (`*`) for local prototype convenience — tighten this
  before any real deployment.
* This prototype has no authentication layer (out of scope for a demo) —
  see "Future enhancements" for adding teacher accounts.
