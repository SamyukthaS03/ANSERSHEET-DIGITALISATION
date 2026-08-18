-- Handwritten Answer Sheet Digitisation Engine
-- SQLite schema (prototype)

CREATE TABLE IF NOT EXISTS students (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    register_number TEXT NOT NULL,
    class_section   TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS answer_sheets (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER,
    original_filename TEXT NOT NULL,
    original_path   TEXT NOT NULL,
    processed_path  TEXT,
    status          TEXT NOT NULL DEFAULT 'uploaded',
        -- uploaded -> preprocessed -> ocr_done -> evaluated -> verified
    raw_ocr_text    TEXT,
    is_demo         INTEGER DEFAULT 0,
    created_at      TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (student_id) REFERENCES students(id)
);

CREATE TABLE IF NOT EXISTS questions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    sheet_id        INTEGER NOT NULL,
    q_number        INTEGER NOT NULL,
    question_text   TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    max_marks       REAL NOT NULL,
    FOREIGN KEY (sheet_id) REFERENCES answer_sheets(id)
);

CREATE TABLE IF NOT EXISTS answers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id     INTEGER NOT NULL,
    ocr_text        TEXT,
    cleaned_text    TEXT,
    ai_mark         REAL,
    ai_similarity   REAL,
    ai_reason       TEXT,
    ai_feedback     TEXT,
    final_mark      REAL,
    final_feedback  TEXT,
    teacher_status  TEXT NOT NULL DEFAULT 'pending',
        -- pending -> accepted -> rejected -> edited
    updated_at      TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id)
);
