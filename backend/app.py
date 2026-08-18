"""
app.py
------
FastAPI backend for the Handwritten Answer Sheet Digitisation & AI
Evaluation prototype.

Run with:
    uvicorn backend.app:app --reload --port 8000
(from the project root, so relative imports resolve correctly)
"""
import csv
import io
import os
import shutil
import sys
import uuid

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- make sibling packages importable when run as `uvicorn backend.app:app` ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from backend import database as db  # noqa: E402
from preprocessing.image_preprocessing import preprocess_image, PreprocessingError  # noqa: E402
from ocr.ocr_engine import run_ocr  # noqa: E402
from recognition.char_recognizer import recognize_characters  # noqa: E402
from evaluation.text_cleaning import clean_text, segment_into_questions  # noqa: E402
from evaluation.semantic_eval import evaluate_answer  # noqa: E402

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
PROCESSED_DIR = os.path.join(BASE_DIR, "results", "processed")
DEMO_DIR = os.path.join(BASE_DIR, "demo_data")
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".pdf"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

app = FastAPI(title="Handwritten Answer Sheet Digitisation Engine (Prototype)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    db.init_db()


# ---------------------------------------------------------------------------
# Pydantic request models
# ---------------------------------------------------------------------------

class StudentIn(BaseModel):
    name: str
    register_number: str
    class_section: str | None = None


class QuestionIn(BaseModel):
    q_number: int
    question_text: str
    expected_answer: str
    max_marks: float


class VerifyIn(BaseModel):
    action: str  # "accept" | "reject" | "edit"
    final_mark: float | None = None
    final_feedback: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sheet_or_404(sheet_id: int):
    row = db.query("SELECT * FROM answer_sheets WHERE id = ?", (sheet_id,), fetchone=True)
    if not row:
        raise HTTPException(404, f"Answer sheet {sheet_id} not found")
    return row


def to_dict(row):
    return dict(row) if row else None


def to_dicts(rows):
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Students
# ---------------------------------------------------------------------------

@app.post("/api/students")
def create_student(payload: StudentIn):
    new_id = db.query(
        "INSERT INTO students (name, register_number, class_section) VALUES (?, ?, ?)",
        (payload.name, payload.register_number, payload.class_section),
        commit=True,
    )
    return to_dict(db.query("SELECT * FROM students WHERE id = ?", (new_id,), fetchone=True))


@app.get("/api/students")
def list_students():
    return to_dicts(db.query("SELECT * FROM students ORDER BY id DESC"))


# ---------------------------------------------------------------------------
# Upload + pipeline
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_sheet(file: UploadFile = File(...), student_id: int | None = Form(None)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXT)}")

    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, safe_name)

    try:
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(file.file, out)
    except Exception as exc:
        raise HTTPException(500, f"Could not save uploaded file: {exc}")

    if os.path.getsize(dest_path) == 0:
        os.remove(dest_path)
        raise HTTPException(400, "Uploaded file is empty.")

    sheet_id = db.query(
        """INSERT INTO answer_sheets (student_id, original_filename, original_path, status)
           VALUES (?, ?, ?, 'uploaded')""",
        (student_id, file.filename, dest_path),
        commit=True,
    )
    result = to_dict(db.query("SELECT * FROM answer_sheets WHERE id = ?", (sheet_id,), fetchone=True))
    result["original_path_rel"] = os.path.relpath(dest_path, BASE_DIR)
    return result


@app.post("/api/sheets/{sheet_id}/preprocess")
def preprocess_sheet(sheet_id: int):
    sheet = sheet_or_404(sheet_id)
    src = sheet["original_path"]

    if src.lower().endswith(".pdf"):
        raise HTTPException(
            400,
            "PDF preprocessing needs an extra dependency (pdf2image + poppler). "
            "For this prototype, please upload a JPG/PNG page image. "
            "See README for enabling PDF support.",
        )

    try:
        outputs = preprocess_image(src, PROCESSED_DIR)
    except PreprocessingError as exc:
        raise HTTPException(422, str(exc))

    db.query(
        "UPDATE answer_sheets SET processed_path = ?, status = 'preprocessed' WHERE id = ?",
        (outputs["final"], sheet_id),
        commit=True,
    )
    # return relative filenames so the frontend can fetch them via /files/
    return {k: os.path.relpath(v, BASE_DIR) for k, v in outputs.items()}


@app.post("/api/sheets/{sheet_id}/ocr")
def ocr_sheet(sheet_id: int):
    sheet = sheet_or_404(sheet_id)
    image_path = sheet["processed_path"] or sheet["original_path"]

    result = run_ocr(image_path)
    db.query(
        "UPDATE answer_sheets SET raw_ocr_text = ?, status = 'ocr_done' WHERE id = ?",
        (result.text, sheet_id),
        commit=True,
    )
    return result.to_dict()


@app.post("/api/sheets/{sheet_id}/recognize-characters")
def recognize_chars(sheet_id: int):
    """Optional demo endpoint: shows isolated MNIST/EMNIST-style digit
    recognition on the preprocessed image, separate from full-page OCR."""
    sheet = sheet_or_404(sheet_id)
    image_path = sheet["processed_path"] or sheet["original_path"]
    return recognize_characters(image_path)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

@app.post("/api/sheets/{sheet_id}/questions")
def add_question(sheet_id: int, payload: QuestionIn):
    sheet_or_404(sheet_id)
    new_id = db.query(
        """INSERT INTO questions (sheet_id, q_number, question_text, expected_answer, max_marks)
           VALUES (?, ?, ?, ?, ?)""",
        (sheet_id, payload.q_number, payload.question_text, payload.expected_answer, payload.max_marks),
        commit=True,
    )
    return to_dict(db.query("SELECT * FROM questions WHERE id = ?", (new_id,), fetchone=True))


@app.get("/api/sheets/{sheet_id}/questions")
def list_questions(sheet_id: int):
    sheet_or_404(sheet_id)
    return to_dicts(
        db.query("SELECT * FROM questions WHERE sheet_id = ? ORDER BY q_number", (sheet_id,))
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@app.post("/api/sheets/{sheet_id}/evaluate")
def evaluate_sheet(sheet_id: int):
    sheet = sheet_or_404(sheet_id)
    if not sheet["raw_ocr_text"]:
        raise HTTPException(400, "Run OCR before evaluation.")

    questions = to_dicts(
        db.query("SELECT * FROM questions WHERE sheet_id = ? ORDER BY q_number", (sheet_id,))
    )
    if not questions:
        raise HTTPException(400, "Add at least one question with an expected answer first.")

    cleaned = clean_text(sheet["raw_ocr_text"])
    segments = segment_into_questions(cleaned)
    segments_by_num = {seg["q_number"]: seg["answer_text"] for seg in segments}

    evaluated = []
    for q in questions:
        student_answer = segments_by_num.get(q["q_number"], "")
        result = evaluate_answer(student_answer, q["expected_answer"], q["max_marks"])

        existing = db.query(
            "SELECT id FROM answers WHERE question_id = ?", (q["id"],), fetchone=True
        )
        if existing:
            db.query(
                """UPDATE answers SET ocr_text=?, cleaned_text=?, ai_mark=?, ai_similarity=?,
                       ai_reason=?, ai_feedback=?, teacher_status='pending', updated_at=datetime('now')
                   WHERE id = ?""",
                (student_answer, student_answer, result["suggested_mark"], result["similarity"],
                 result["reason"], result["feedback"], existing["id"]),
                commit=True,
            )
            answer_id = existing["id"]
        else:
            answer_id = db.query(
                """INSERT INTO answers (question_id, ocr_text, cleaned_text, ai_mark, ai_similarity,
                       ai_reason, ai_feedback, teacher_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')""",
                (q["id"], student_answer, student_answer, result["suggested_mark"], result["similarity"],
                 result["reason"], result["feedback"]),
                commit=True,
            )

        evaluated.append(to_dict(db.query("SELECT * FROM answers WHERE id = ?", (answer_id,), fetchone=True)))

    db.query("UPDATE answer_sheets SET status = 'evaluated' WHERE id = ?", (sheet_id,), commit=True)
    return {"engine_used": evaluated[0]["ai_reason"] if evaluated else None, "answers": evaluated}


@app.get("/api/sheets/{sheet_id}/answers")
def get_answers(sheet_id: int):
    sheet_or_404(sheet_id)
    rows = db.query(
        """SELECT a.*, q.q_number, q.question_text, q.expected_answer, q.max_marks
           FROM answers a JOIN questions q ON a.question_id = q.id
           WHERE q.sheet_id = ? ORDER BY q.q_number""",
        (sheet_id,),
    )
    return to_dicts(rows)


# ---------------------------------------------------------------------------
# Teacher verification (teacher's mark always wins)
# ---------------------------------------------------------------------------

@app.put("/api/answers/{answer_id}/verify")
def verify_answer(answer_id: int, payload: VerifyIn):
    row = db.query("SELECT * FROM answers WHERE id = ?", (answer_id,), fetchone=True)
    if not row:
        raise HTTPException(404, "Answer not found")

    if payload.action == "accept":
        final_mark = row["ai_mark"]
        final_feedback = row["ai_feedback"]
        status = "accepted"
    elif payload.action == "reject":
        final_mark = payload.final_mark if payload.final_mark is not None else 0.0
        final_feedback = payload.final_feedback or "Rejected by teacher - please review manually."
        status = "rejected"
    elif payload.action == "edit":
        if payload.final_mark is None:
            raise HTTPException(400, "final_mark is required for an edit action")
        final_mark = payload.final_mark
        final_feedback = payload.final_feedback if payload.final_feedback is not None else row["ai_feedback"]
        status = "edited"
    else:
        raise HTTPException(400, "action must be one of: accept, reject, edit")

    db.query(
        """UPDATE answers SET final_mark=?, final_feedback=?, teacher_status=?, updated_at=datetime('now')
           WHERE id = ?""",
        (final_mark, final_feedback, status, answer_id),
        commit=True,
    )
    return to_dict(db.query("SELECT * FROM answers WHERE id = ?", (answer_id,), fetchone=True))


# ---------------------------------------------------------------------------
# Sheets / Results / Dashboard
# ---------------------------------------------------------------------------

@app.get("/api/sheets")
def list_sheets():
    rows = db.query(
        """SELECT s.*, st.name as student_name, st.register_number
           FROM answer_sheets s LEFT JOIN students st ON s.student_id = st.id
           ORDER BY s.id DESC"""
    )
    return to_dicts(rows)


@app.get("/api/sheets/{sheet_id}/results")
def sheet_results(sheet_id: int):
    sheet = sheet_or_404(sheet_id)
    student = None
    if sheet["student_id"]:
        student = to_dict(db.query("SELECT * FROM students WHERE id = ?", (sheet["student_id"],), fetchone=True))

    rows = to_dicts(db.query(
        """SELECT a.*, q.q_number, q.question_text, q.max_marks
           FROM answers a JOIN questions q ON a.question_id = q.id
           WHERE q.sheet_id = ? ORDER BY q.q_number""",
        (sheet_id,),
    ))

    total_marks = 0.0
    max_marks = 0.0
    for r in rows:
        max_marks += r["max_marks"] or 0
        # If the teacher hasn't verified yet, fall back to the AI suggestion
        # for a live preview total, but this should be flagged as provisional.
        mark = r["final_mark"] if r["final_mark"] is not None else r["ai_mark"]
        total_marks += mark or 0

    percentage = round((total_marks / max_marks) * 100, 2) if max_marks else 0.0
    all_verified = all(r["teacher_status"] != "pending" for r in rows) if rows else False

    return {
        "sheet_id": sheet_id,
        "student": student,
        "total_marks": round(total_marks, 2),
        "max_marks": round(max_marks, 2),
        "percentage": percentage,
        "fully_verified": all_verified,
        "questions": rows,
    }


@app.get("/api/sheets/{sheet_id}/export")
def export_csv(sheet_id: int):
    results = sheet_results(sheet_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Student Name", "Register Number", "Question No", "Question",
                      "Max Marks", "AI Suggested Mark", "Final Mark", "Status"])
    student = results["student"] or {}
    for q in results["questions"]:
        writer.writerow([
            student.get("name", ""), student.get("register_number", ""),
            q["q_number"], q["question_text"], q["max_marks"],
            q["ai_mark"], q["final_mark"], q["teacher_status"],
        ])
    writer.writerow([])
    writer.writerow(["TOTAL", "", "", "", results["max_marks"], "", results["total_marks"],
                      f"{results['percentage']}%"])
    buf.seek(0)

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=result_sheet_{sheet_id}.csv"},
    )


@app.get("/api/dashboard/stats")
def dashboard_stats():
    total_sheets = db.query("SELECT COUNT(*) as c FROM answer_sheets", fetchone=True)["c"]
    evaluated = db.query(
        "SELECT COUNT(*) as c FROM answer_sheets WHERE status IN ('evaluated','verified')",
        fetchone=True,
    )["c"]
    pending_review = db.query(
        "SELECT COUNT(*) as c FROM answers WHERE teacher_status = 'pending'", fetchone=True
    )["c"]
    total_students = db.query("SELECT COUNT(*) as c FROM students", fetchone=True)["c"]
    return {
        "total_sheets": total_sheets,
        "evaluated_sheets": evaluated,
        "pending_review_answers": pending_review,
        "total_students": total_students,
    }


# ---------------------------------------------------------------------------
# Demo mode - works fully offline, no API keys needed
# ---------------------------------------------------------------------------

@app.post("/api/demo/load")
def load_demo():
    """Creates a demo student + answer sheet (using the bundled sample
    image), sample questions, and runs the full pipeline automatically
    so the whole flow can be demonstrated without internet access."""
    sample_image = os.path.join(DEMO_DIR, "sample_answer_sheet.png")
    if not os.path.exists(sample_image):
        raise HTTPException(500, "Demo sample image missing from demo_data/. See README.")

    student_id = db.query(
        "INSERT INTO students (name, register_number, class_section) VALUES (?, ?, ?)",
        ("Demo Student", "DEMO-001", "10-A"),
        commit=True,
    )

    dest_path = os.path.join(UPLOAD_DIR, f"demo_{uuid.uuid4().hex}.png")
    shutil.copyfile(sample_image, dest_path)

    sheet_id = db.query(
        """INSERT INTO answer_sheets (student_id, original_filename, original_path, status, is_demo)
           VALUES (?, ?, ?, 'uploaded', 1)""",
        (student_id, "sample_answer_sheet.png", dest_path),
        commit=True,
    )

    outputs = preprocess_image(dest_path, PROCESSED_DIR)
    db.query(
        "UPDATE answer_sheets SET processed_path = ?, status = 'preprocessed' WHERE id = ?",
        (outputs["final"], sheet_id),
        commit=True,
    )

    ocr_result = run_ocr(outputs["final"])
    db.query(
        "UPDATE answer_sheets SET raw_ocr_text = ?, status = 'ocr_done' WHERE id = ?",
        (ocr_result.text, sheet_id),
        commit=True,
    )

    demo_questions = [
        (1, "What is photosynthesis?",
         "Photosynthesis is the process by which green plants use sunlight, water and "
         "carbon dioxide to prepare their own food and release oxygen.", 5),
        (2, "State Newton's second law of motion.",
         "Newton's second law states that force equals mass times acceleration (F = m x a).", 5),
        (3, "What is 25 + 37?", "62", 2),
    ]
    for q_number, qtext, expected, marks in demo_questions:
        db.query(
            """INSERT INTO questions (sheet_id, q_number, question_text, expected_answer, max_marks)
               VALUES (?, ?, ?, ?, ?)""",
            (sheet_id, q_number, qtext, expected, marks),
            commit=True,
        )

    evaluate_sheet(sheet_id)

    return {"sheet_id": sheet_id, "student_id": student_id, "message": "Demo data loaded and evaluated."}


# ---------------------------------------------------------------------------
# Static file serving (processed images + frontend)
# ---------------------------------------------------------------------------

@app.get("/files/{subpath:path}")
def get_file(subpath: str):
    full_path = os.path.join(BASE_DIR, subpath)
    if not os.path.abspath(full_path).startswith(BASE_DIR) or not os.path.exists(full_path):
        raise HTTPException(404, "File not found")
    return FileResponse(full_path)


FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
