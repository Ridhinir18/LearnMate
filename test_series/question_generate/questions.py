import json
import re 
import asyncio
import unicodedata
import math
import time
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from fastapi.security import APIKeyHeader
from dotenv import load_dotenv

from config import JWT_SECRET_KEY
from llm_helper import ask_llm
from test_series.uploads.upload import extract_text_from_bytes

load_dotenv()

router = APIRouter(
    tags=["Question Generation"]
)

token_security_scheme = APIKeyHeader(name="Token", auto_error=False)

def JWT_AUTHENTICATION(incoming_token: str = Depends(token_security_scheme)):
    secret_target = JWT_SECRET_KEY 
    if not secret_target or not incoming_token or incoming_token.strip() != secret_target.strip():
        raise HTTPException(
            status_code=401,
            detail="Wrong or missing token."
        )
    return {"user": "developer_admin"}

def chunking_text(text: str, max_chars: int = 2500, overlap_chars: int = 400) -> list:
    """
    High-speed chunking engine. Lowered max_chars to 2500 to stay safely
    below the free LLM tokens-per-minute limit.
    """
    chunks = []
    
    if "--- PAGE_BREAK ---" in text:
        raw_pages = text.split("--- PAGE_BREAK ---")
        current_chunk = []
        current_len = 0
        
        for page in raw_pages:
            page = page.strip()
            if not page:
                continue
            
            if len(page) > max_chars:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_len = 0
                chunks.append(page)
                continue

            if current_len + len(page) > max_chars and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [page]
                current_len = len(page)
            else:
                current_chunk.append(page)
                current_len += len(page)
                
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
        return chunks

    text_length = len(text)
    if text_length <= max_chars:
        return [text]

    start = 0
    while start < text_length:
        end = start + max_chars
        
        if end < text_length:
            last_newline = text.rfind("\n", start, end)
            if last_newline != -1 and last_newline > start:
                end = last_newline

        chunk_text = text[start:end]
        chunks.append(chunk_text)
        start = end - overlap_chars
        
        if max_chars <= overlap_chars:
            break
            
    return chunks



# LaTeX commands that look like JSON escapes (\f, \t, \b, \r, \n) - they must be protected
LATEX_LOOKALIKES = (
    "frac|times|theta|tan|text|to|beta|bar|binom|right|rho|neq|ne|nu|nabla|not|neg|forall|flat"
)


def fix_backslashes(raw: str) -> str:
    """
    The LLM writes LaTeX (like frac, times, sqrt) with a single backslash inside JSON.
    A single backslash breaks JSON. This function doubles those backslashes so the JSON can be read.
    """
    # step 1: \frac, \times ... look like \f, \t (valid JSON escapes) but are LaTeX
    raw = re.sub(r"\\\\|\\(?=(?:" + LATEX_LOOKALIKES + r")\b)",
                 lambda m: m.group(0) if m.group(0) == "\\\\" else "\\\\", raw)
    # step 2: any other backslash which is not a valid JSON escape
    raw = re.sub(r'\\\\|\\(?!["/bfnrt]|u[0-9a-fA-F]{4})',
                 lambda m: m.group(0) if m.group(0) == "\\\\" else "\\\\", raw)
    return raw


def read_json(raw_content: str) -> dict:
    raw_content = raw_content.strip()
    if raw_content.startswith("```"):
        raw_content = re.sub(r"^```(?:json)?\s*|```$", "", raw_content, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw_content)
    except json.JSONDecodeError:
        return json.loads(fix_backslashes(raw_content))


async def ask_for_questions(prompt: str):
    """
    Sends the prompt to the free LLM and returns a list of question dictionaries.
    Returns None if it failed (so the caller can count the failed parts).
    """
    messages = [
        {
            "role": "system",
            "content": "You are an automated academic parsing engine. Generate clean JSON objects. Never output null values."
        },
        {"role": "user", "content": prompt}
    ]

    max_retries = 4
    wait_time = 3.0

    for attempt in range(max_retries):
        try:
            loop = asyncio.get_running_loop()
            raw_content = await loop.run_in_executor(
                None,
                lambda: ask_llm(messages, json_mode=True, temperature=0.2, max_tokens=3000)
            )
            data = read_json(raw_content)
            if isinstance(data, dict) and isinstance(data.get("questions"), list):
                return data["questions"]
            return []
        except Exception as e:
            print(f"[TEST SERIES] attempt {attempt + 1}/{max_retries} failed: {str(e)[:200]}")
            if attempt < max_retries - 1:
                await asyncio.sleep(wait_time)
                wait_time *= 2
    return None


JSON_BLUEPRINT = """{
  "questions": [
    {
      "QuestionNumber": "1",
      "Subject": "Precise academic subject",
      "Topic": "Precise topic",
      "Difficulty": "Easy/Medium/Hard",
      "Language": "Language of the text",
      "Type": "Multiple Choice",
      "Question": "The question text",
      "Options": ["Option A", "Option B", "Option C", "Option D"],
      "RightAnswer": "The correct option, copied exactly from Options",
      "Explanation": "Short step-by-step explanation"
    }
  ]
}"""

MATH_RULE = (
    "Write every mathematical expression in LaTeX between $ signs, for example $x^2$ or $\\\\frac{a}{b}$. "
    "Because the answer is JSON, every backslash must be written twice."
)


async def Process_chunk(chunk: str, filename: str):
    """EXTRACT mode: the file already has questions, find them."""
    if not chunk.strip() or len(chunk.strip()) < 30:
        return []

    prompt = (
        "You are an expert academic evaluator. Find ALL question blocks in the text below and extract them.\n"
        "RULES:\n"
        "- Keep the maths and the language (English or Hindi) as it is. Devnagari numbers also mark questions.\n"
        "- If a question has no options, create 4 sensible options.\n"
        "- If the right answer or explanation is missing, solve the question and write a short explanation.\n"
        "- Never return null, None or empty strings.\n"
        "- " + MATH_RULE + "\n\n"
        "Text:\n\"\"\"\n" + chunk + "\n\"\"\"\n\n"
        "Return ONLY valid JSON like this:\n" + JSON_BLUEPRINT
    )
    return await ask_for_questions(prompt)


async def Generate_chunk(chunk: str, how_many: int, already_made: list):
    """GENERATE mode: the file is notes, create new questions from it."""
    avoid_text = ""
    if already_made:
        short_list = [q[:90] for q in already_made[-25:]]
        avoid_text = "Do NOT repeat these questions:\n- " + "\n- ".join(short_list) + "\n\n"

    prompt = (
        f"You are an expert teacher. Create exactly {how_many} multiple choice questions from the study material below.\n"
        "RULES:\n"
        "- Use only the material. Cover different ideas, not the same point again.\n"
        "- Each question has exactly 4 options and only one is correct.\n"
        "- RightAnswer must be copied exactly from the Options.\n"
        "- Mix Easy, Medium and Hard. Write in the same language as the material.\n"
        "- Add a short explanation for every answer.\n"
        "- " + MATH_RULE + "\n\n"
        + avoid_text +
        "Study material:\n\"\"\"\n" + chunk + "\n\"\"\"\n\n"
        "Return ONLY valid JSON like this:\n" + JSON_BLUEPRINT
    )
    return await ask_for_questions(prompt)


def clean_and_dedupe(all_questions: list) -> list:
    """Remove repeated questions and fix empty fields."""
    seen_hashes = set()
    result = []

    for question_obj in all_questions:
        if not isinstance(question_obj, dict):
            continue

        raw_question_text = question_obj.get("Question") or question_obj.get("question") or ""
        raw_question_text = unicodedata.normalize("NFKC", str(raw_question_text)).strip()

        normalized_key = re.sub(r"[^a-zA-Z0-9\u0900-\u097F]", "", raw_question_text).lower().strip()
        if not normalized_key or normalized_key in seen_hashes:
            continue
        seen_hashes.add(normalized_key)

        raw_options = question_obj.get("Options") or question_obj.get("options")
        if (not isinstance(raw_options, list) or len(raw_options) == 0
                or any(o is None or str(o).strip().lower() in ["none", "null"] for o in raw_options)):
            raw_options = ["Option A", "Option B", "Option C", "Option D"]
        options = [str(o).strip() for o in raw_options]

        raw_answer = question_obj.get("RightAnswer") or question_obj.get("rightAnswer") or ""
        raw_answer = str(raw_answer).strip()
        if raw_answer.lower() in ["none", "null", ""]:
            raw_answer = options[0]
        # if the answer is only a letter like "B", change it to the real option text
        if raw_answer.upper() in ["A", "B", "C", "D"] and raw_answer not in options:
            index = ["A", "B", "C", "D"].index(raw_answer.upper())
            if index < len(options):
                raw_answer = options[index]

        raw_explanation = question_obj.get("Explanation") or question_obj.get("explanation") or ""
        if str(raw_explanation).strip().lower() in ["none", "null", ""]:
            raw_explanation = "Explanation not available."

        result.append({
            "QuestionNumber": str(len(result) + 1),
            "Subject": question_obj.get("Subject") or question_obj.get("subject") or "General Evaluation",
            "Topic": question_obj.get("Topic") or question_obj.get("topic") or "Core Analytics",
            "Difficulty": question_obj.get("Difficulty") or question_obj.get("difficulty") or "Medium",
            "Language": question_obj.get("Language") or question_obj.get("language") or "English",
            "Type": question_obj.get("Type") or question_obj.get("type") or "Multiple Choice",
            "Question": raw_question_text,
            "Options": options,
            "RightAnswer": raw_answer,
            "Explanation": str(raw_explanation).strip(),
        })
    return result


@router.post("/generate")
async def generate_questions(
    file: UploadFile = File(...),
    num_questions: int = Form(10),
    mode: str = Form("generate"),
    _: dict = Depends(JWT_AUTHENTICATION),
):
    """
    mode = "generate" : the file is NOTES. Create `num_questions` new questions from it.
    mode = "extract"  : the file already HAS questions. Extract them
                        (num_questions = maximum to return, 0 = all).
    """
    allowed_extensions = {"pdf", "csv", "txt", "docx", "xlsx"}
    filename_parts = file.filename.split(".")
    ext = filename_parts[-1].lower() if len(filename_parts) > 1 else ""

    if ext not in allowed_extensions:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported file format '.{ext}'. Supported: PDF, CSV, TXT, DOCX or XLSX.")
    if mode not in ("generate", "extract"):
        raise HTTPException(status_code=400, detail="mode must be 'generate' or 'extract'.")
    if num_questions < 0 or num_questions > 100:
        raise HTTPException(status_code=400, detail="Number of questions must be between 1 and 100.")
    if mode == "generate" and num_questions < 1:
        raise HTTPException(status_code=400, detail="Please tell how many questions you need (1 to 100).")

    try:
        file_bytes = await file.read()
        source_text = extract_text_from_bytes(file_bytes, file.filename)
    except Exception as parse_error:
        raise HTTPException(status_code=422, detail=f"Could not read the file: {str(parse_error)}")

    if not source_text or not source_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in the file (scanned PDF or empty file).")

    all_questions = []
    parts_failed = 0
    parts_used = 0
    parts_skipped = 0

    if mode == "extract":
        # ---------- the file already has questions ----------
        text_chunks = chunking_text(source_text, max_chars=2500, overlap_chars=400)
        MAX_PARTS = 30      # free LLM limit protection
        parts_skipped = max(0, len(text_chunks) - MAX_PARTS)
        text_chunks = text_chunks[:MAX_PARTS]

        for i, chunk in enumerate(text_chunks):
            result = await Process_chunk(chunk, file.filename)
            parts_used += 1
            if result is None:
                parts_failed += 1
            else:
                all_questions.extend(result)
            if i < len(text_chunks) - 1:
                await asyncio.sleep(1.0)

        final_questions = clean_and_dedupe(all_questions)
        if num_questions > 0:
            final_questions = final_questions[:num_questions]

    else:
        # ---------- the file is notes: create new questions ----------
        text_chunks = chunking_text(source_text, max_chars=6000, overlap_chars=300)
        text_chunks = [c for c in text_chunks if len(c.strip()) >= 50]
        if not text_chunks:
            raise HTTPException(status_code=400, detail="The file has too little text to make questions.")

        PER_CALL = 8                                   # questions asked in one LLM call
        max_calls = min(12, math.ceil(num_questions / PER_CALL) + 2)

        # choose parts spread evenly over the whole file
        how_many_parts = min(len(text_chunks), max_calls)
        chosen = [text_chunks[int(i * len(text_chunks) / how_many_parts)] for i in range(how_many_parts)]

        final_questions = []
        calls_done = 0
        while len(final_questions) < num_questions and calls_done < max_calls:
            need = num_questions - len(final_questions)
            ask_now = min(need + 1, PER_CALL)           # +1 extra, in case of a repeated question
            chunk = chosen[calls_done % len(chosen)]
            already = [q["Question"] for q in final_questions]

            result = await Generate_chunk(chunk, ask_now, already)
            calls_done += 1
            parts_used += 1
            if result is None:
                parts_failed += 1
            else:
                all_questions.extend(result)
                final_questions = clean_and_dedupe(all_questions)

            await asyncio.sleep(1.0)

        final_questions = final_questions[:num_questions]
        # question numbers again 1..N
        for number, q in enumerate(final_questions, start=1):
            q["QuestionNumber"] = str(number)

    if len(final_questions) == 0 and parts_failed > 0:
        raise HTTPException(
            status_code=429,
            detail="The free AI limit is reached or the AI is busy. Please wait one minute and try again."
        )

    return {
        "test_metadata": {
            "total_questions": len(final_questions),
            "requested_questions": num_questions,
            "mode": mode,
            "source_file": file.filename,
            "parts_sent_to_ai": parts_used,
            "parts_failed": parts_failed,
            "parts_skipped_too_long": parts_skipped,
        },
        "questions": final_questions,
    }
