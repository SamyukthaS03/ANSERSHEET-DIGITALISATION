"""
semantic_eval.py
-----------------
Compares a student's (OCR'd) answer against a teacher-supplied expected
answer using SEMANTIC similarity rather than exact keyword matching,
and turns that into a suggested mark + short, explainable rationale.

The AI suggestion is always a *suggestion* - see backend/app.py's
verification endpoints, where the teacher's final mark always
overrides it.

Three-tier fallback so the prototype runs anywhere, including fully
offline demo mode:
    1. sentence-transformers (Sentence-BERT embeddings + cosine similarity)
       - best quality, needs the package + a one-time model download.
    2. scikit-learn TF-IDF + cosine similarity
       - decent keyword/phrase-overlap proxy, pure-Python + numpy, no
         internet needed after `pip install scikit-learn`.
    3. difflib.SequenceMatcher (Python standard library)
       - always available, guarantees demo mode works with zero extra
         installs.
The tier actually used is reported back so the UI can be transparent
about it (important - never claim more accuracy than was used).
"""
import difflib
import re

_SBERT_MODEL = None
_SBERT_LOAD_ATTEMPTED = False

_TFIDF_AVAILABLE = None


def _try_load_sbert():
    global _SBERT_MODEL, _SBERT_LOAD_ATTEMPTED
    if _SBERT_LOAD_ATTEMPTED:
        return _SBERT_MODEL
    _SBERT_LOAD_ATTEMPTED = True
    try:
        from sentence_transformers import SentenceTransformer
        _SBERT_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _SBERT_MODEL = None
    return _SBERT_MODEL


def _check_tfidf():
    global _TFIDF_AVAILABLE
    if _TFIDF_AVAILABLE is None:
        try:
            import sklearn  # noqa: F401
            _TFIDF_AVAILABLE = True
        except Exception:
            _TFIDF_AVAILABLE = False
    return _TFIDF_AVAILABLE


def _similarity_sbert(student_text: str, expected_text: str) -> float:
    from sentence_transformers import util
    model = _SBERT_MODEL
    emb = model.encode([student_text, expected_text], convert_to_tensor=True)
    score = util.cos_sim(emb[0], emb[1]).item()
    return max(0.0, min(1.0, score))


def _similarity_tfidf(student_text: str, expected_text: str) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([student_text, expected_text])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return max(0.0, min(1.0, float(score)))


def _similarity_difflib(student_text: str, expected_text: str) -> float:
    ratio = difflib.SequenceMatcher(None, student_text.lower(), expected_text.lower()).ratio()
    return max(0.0, min(1.0, ratio))


def _keyword_overlap(student_text: str, expected_text: str) -> list:
    """Small explainability aid: which expected-answer keywords showed up."""
    stop = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "on", "it", "was", "by"}
    expected_words = {
        w for w in re.findall(r"[a-zA-Z]+", expected_text.lower()) if w not in stop and len(w) > 2
    }
    student_words = set(re.findall(r"[a-zA-Z]+", student_text.lower()))
    found = sorted(expected_words & student_words)
    missing = sorted(expected_words - student_words)
    return found, missing


def evaluate_answer(student_text: str, expected_answer: str, max_marks: float) -> dict:
    """
    Returns a dict with the suggested mark, similarity score, engine
    used, a short human-readable reason, and short feedback text.
    """
    student_text = (student_text or "").strip()
    expected_answer = (expected_answer or "").strip()

    if not student_text:
        return {
            "similarity": 0.0,
            "suggested_mark": 0.0,
            "engine": "none",
            "reason": "No answer text was detected for this question.",
            "feedback": "No answer found. Please check the scan or ask the student to re-submit.",
        }

    model = _try_load_sbert()
    if model is not None:
        similarity = _similarity_sbert(student_text, expected_answer)
        engine = "sentence-bert (all-MiniLM-L6-v2)"
    elif _check_tfidf():
        similarity = _similarity_tfidf(student_text, expected_answer)
        engine = "tfidf-cosine (fallback - sentence-transformers not installed)"
    else:
        similarity = _similarity_difflib(student_text, expected_answer)
        engine = "difflib-sequence-match (offline fallback)"

    suggested_mark = round(similarity * max_marks, 2)
    found, missing = _keyword_overlap(student_text, expected_answer)

    reason_parts = [f"Semantic similarity to the expected answer: {similarity * 100:.0f}%."]
    if found:
        reason_parts.append(f"Key ideas matched: {', '.join(found[:6])}.")
    if missing:
        reason_parts.append(f"Possibly missing: {', '.join(missing[:6])}.")
    reason = " ".join(reason_parts)

    if similarity >= 0.8:
        feedback = "Strong answer - covers the expected concept well."
    elif similarity >= 0.5:
        feedback = "Partially correct - some key points are present but the answer could be more complete."
    elif similarity >= 0.25:
        feedback = "Weak match to the expected answer - review the core concept for this question."
    else:
        feedback = "Answer does not appear to match the expected concept. Please review manually."

    return {
        "similarity": round(similarity, 3),
        "suggested_mark": suggested_mark,
        "engine": engine,
        "reason": reason,
        "feedback": feedback,
    }
