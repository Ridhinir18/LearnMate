import re
from fastapi import APIRouter, HTTPException
from database import DB
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas
from .SyllabusProcessing import get_vector_list
from llm_helper import ask_llm

router = APIRouter(tags=["Doubt Solver"])

# smaller distance = more similar. Chunks above this number are ignored.
MAX_DISTANCE_ALLOWED = 0.85


def get_youtube_id(source_str: str):
    
    if not source_str:
        return None
    regex_pattern = r"(?:v=|\/shorts\/|\/embed\/|\/live\/|\/v\/|youtu\.be\/|\/v=|^)([a-zA-Z0-9_-]{11})"
    regex_match = re.search(regex_pattern, source_str.strip())
    return regex_match.group(1) if regex_match else None


def find_in_youtube(db, yt_id, query_vector):
    """Search the notes of one YouTube video. Returns list of texts."""
    target_model = models.VideoSummary if hasattr(models, 'VideoSummary') else models.Lesson
    embedding_col = target_model.summary_embedding if hasattr(target_model, 'summary_embedding') else target_model.lesson_embedding
    id_filter = target_model.video_id == yt_id if hasattr(target_model, 'video_id') else target_model.title.ilike(f"%{yt_id}%")
    text_col = target_model.detailed_notes if hasattr(target_model, 'detailed_notes') else target_model.content

    rows = (
        db.query(target_model, embedding_col.cosine_distance(query_vector).label("distance"))
        .filter(id_filter)
        .order_by("distance")
        .limit(4)
        .all()
    )

    texts = []
    for row in rows:
        if row.distance <= MAX_DISTANCE_ALLOWED:
            text_content = getattr(row[0], text_col.key)
            if text_content and text_content.strip():
                texts.append(text_content)
    return texts


def find_in_documents(db, file_name, source_id, query_vector):
    """Search the uploaded documents. Returns (list of texts, list of file names)."""

    # if only the id is given, find the file name of that id
    if source_id and not file_name:
        one_row = db.query(models.Document).filter(models.Document.id == source_id).first()
        if one_row:
            file_name = one_row.filename

    query = db.query(
        models.Document,
        models.Document.embedding.cosine_distance(query_vector).label("distance")
    )

    # if file name is given, search only inside that file, else search all files
    if file_name:
        query = query.filter(models.Document.filename == file_name)

    rows = query.order_by("distance").limit(6).all()

    texts = []
    file_names = []
    seen_texts = set()
    for row in rows:
        if row.distance > MAX_DISTANCE_ALLOWED:
            continue
        clean_text = " ".join(row.Document.text_content.split())
        if clean_text not in seen_texts:
            seen_texts.add(clean_text)
            texts.append(row.Document.text_content)
            if row.Document.filename not in file_names:
                file_names.append(row.Document.filename)
    return texts, file_names


def clean_answer(text: str) -> str:
    """The web page shows markdown (bold, tables) and maths, so we only remove extra spaces."""
    return text.strip()


FORMAT_RULES = (
    "Write maths in LaTeX: use $...$ inside a sentence and $$...$$ for a formula on its own line. "
    "Never use \\( \\) or \\[ \\]. "
    "Do not use \\displaystyle. "
    "If a table helps, use a normal markdown table. "
    "Keep the answer short and in simple words."
)


def answer_from_notes(question, context):
    """Ask the LLM to answer only from the notes. Returns None if it is not there."""
    system_prompt = (
        "You are a helpful teacher. Answer the student's question using ONLY the "
        "Reference Material below. " + FORMAT_RULES + " "
        "If the answer is not present in the material, reply with exactly: NOT_FOUND\n\n"
        "Reference Material:\n" + context
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    reply = ask_llm(messages, temperature=0.2, max_tokens=800)
    if "NOT_FOUND" in reply:
        return None
    return clean_answer(reply)


def answer_from_general_knowledge(question):
    """Used when the teacher's notes do not have the answer."""
    system_prompt = (
        "You are a helpful teacher. Answer the student's question. " + FORMAT_RULES
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return clean_answer(ask_llm(messages, temperature=0.3, max_tokens=800))


@router.post("/ask-doubt")
def ask_doubt(payload: schemas.DoubtSolverQuery, db: DB):
    try:
        query_vector = get_vector_list(payload.question)
        yt_id = get_youtube_id(payload.source)

        texts = []
        file_names = []

        # Step 1: search the teacher's uploaded data
        if yt_id:
            texts = find_in_youtube(db, yt_id, query_vector)
            if texts:
                file_names = ["YouTube: " + yt_id]
        else:
            texts, file_names = find_in_documents(db, payload.source, payload.source_id, query_vector)

        # Step 2: try to answer from the notes
        if texts:
            context = re.sub(r"\s+", " ", " ".join(texts[:4])).strip()
            context = context[:16000]
            notes_answer = answer_from_notes(payload.question, context)
            if notes_answer:
                return {"answer": notes_answer, "from_notes": True, "sources": file_names}

        # Step 3: notes do not have the answer, so use general knowledge
        general_answer = answer_from_general_knowledge(payload.question)
        return {"answer": general_answer, "from_notes": False, "sources": []}

    except Exception as err:
        print(f"[DOUBT ERROR]: {str(err)}")
        raise HTTPException(status_code=500, detail=f"Doubt Solver error: {str(err)}")
