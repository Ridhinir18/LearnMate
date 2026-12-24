import os
import re
import time
import json
import asyncio
import pdfplumber
import shutil
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, File, HTTPException, UploadFile, Depends, BackgroundTasks, status
from sqlalchemy.orm import Session
from llm_helper import ask_llm
from sentence_transformers import SentenceTransformer
from huggingface_hub import batch_bucket_files
from database import get_db, SessionLocal
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas

router = APIRouter(tags=["syllabus"])

my_workers = ThreadPoolExecutor(max_workers=4)
ai_model = SentenceTransformer("all-MiniLM-L6-v2")
hf_token = os.getenv("HF_TOKEN")
HF_BUCKET_ID = os.getenv("HF_BUCKET_ID", "your-username/academic-vault")



def call_llm_with_retry(messages: list, response_format=None, max_retries=5, model=None):
    """
    Calls the LLM (free models only, see llm_helper.py).
    If all free models are busy / limit reached, wait and try again.
    
    """
    retries = 0
    wait_time = 3.0

    while True:
        try:
            return ask_llm(
                messages,
                json_mode=bool(response_format),
                temperature=0.0,
                max_tokens=4000,
            )
        except Exception as error_msg:
            retries += 1
            if retries > max_retries:
                raise error_msg
            print(f"[LLM LIMIT]: Waiting {wait_time} seconds... (Attempt {retries}/{max_retries})")
            time.sleep(wait_time)
            wait_time *= 2.0


def get_vector_list(my_text: str) -> list:
    if not my_text or not my_text.strip():
        return [0.0] * 384
    return ai_model.encode(my_text).tolist()


def break_pdf_into_chunks(pdf_path: str, max_size: int = 4000, overlap_size: int = 800) -> list:
    full_text = ""
    syllabus_signals = [
        "syllabus", "curriculum", "course contents", "topics", "unit", "chapter", 
        "module", "examination", "study material", "academic", "course outline", 
        "subject matter", "course structure",
    ]
    noise_keywords = [
        "grading policy", "office hours", "attendance rules", "how to apply", 
        "eligibility criteria", "rulebook", "terms and conditions", "candidate instructions",
    ]
    with pdfplumber.open(pdf_path) as pdf_file:
        for single_page in pdf_file.pages:
            page_text = single_page.extract_text(layout=False)
            if page_text:
                lower_text = page_text.lower()
                is_syllabus_page = any(word in lower_text for word in syllabus_signals)
                if is_syllabus_page:
                    clean_lines = []
                    for line in page_text.splitlines():
                        if not any(word in line.lower() for word in noise_keywords):
                            clean_lines.append(line)
                    full_text += "\n".join(clean_lines) + "\n"
                
    full_text = re.sub(r"[ \t]+", " ", full_text)
    if len(full_text.strip()) < 100:
        full_text = ""
        with pdfplumber.open(pdf_path) as pdf_file:
            for single_page in pdf_file.pages:
                page_text = single_page.extract_text(layout=False)
                if page_text:
                    full_text += page_text + "\n"
        full_text = re.sub(r"[ \t]+", " ", full_text)

    final_chunks = []
    current_index = 0
    total_length = len(full_text)
    if total_length <= max_size:
        return [full_text.strip()]
    while current_index < total_length:
        end_index = min(current_index + max_size, total_length)
        small_chunk = full_text[current_index:end_index]
        final_chunks.append(small_chunk.strip())
        current_index += max_size - overlap_size
    return final_chunks


def get_course_title(first_chunk: str) -> str:
    prompt = f"Analyze the text and extract ONLY the main course or exam title name. Return nothing but the raw string.\nText: {first_chunk[:1000]}"
    messages = [{"role": "user", "content": prompt}]
    try:
        content = call_llm_with_retry(messages)
        return content.replace('"', "")
    except Exception:
        return "Comprehensive Academic Syllabus"


def get_sections_and_lessons(chunk_text: str) -> dict:
    prompt = f"""
    Analyze the following text excerpt and identify if it contains an academic curriculum, exam topics, or educational modules.
    CRITICAL FILTRATION & EXTRACTION RULES:
    1. If this text contains ONLY general information, background history, guidelines, cover pages, application forms, instructions to candidates, eligibility criteria, or non-educational content, you MUST return an empty sections list: {{"sections": []}}.
    2. Only extract data if there are explicit, real academic subjects, units, chapters, or exam study topics.
    3. DO NOT summarize, paraphrase, or invent descriptions for the topics.
    4. Under each valid section, extract the exact topic names, keywords, or subject terms exactly as they appear in the PDF and place them as strings inside the 'lessons' array.
    5. Extract every single topic. Do not leave out or skip any academic material.
    Your response must match this JSON schema format perfectly:
    {{
        "sections": [
            {{
                "title": "Name of the unit, chapter, or core module theme",
                "lessons": [
                    "Exact Name of Topic 1 from PDF",
                    "Exact Name of Topic 2 from PDF"
                ]
            }}
        ]
    }}
    TEXT EXCERPT FOR TESTING AND EXTRACTION:
    {chunk_text}
    """
    messages = [
        {
            "role": "system",
            "content": "You are an exhaustive syllabus parsing machine. Your priority is to extract only real academic curriculum topics and discard unrelated background text. You must return your response as a valid JSON object.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        raw_json = call_llm_with_retry(messages, response_format={"type": "json_object"})
        return json.loads(raw_json)
    except Exception as e:
        print(f"[LLM ERROR]: Failed to parse section content: {str(e)}")
        return {"sections": []}

def upload_file_to_hf_bucket(local_file_path: str, remote_path: str):
    try:
        batch_bucket_files(
            bucket_id=HF_BUCKET_ID,
            add=[(local_file_path, remote_path)],
            token=hf_token
        )
    except Exception as e:
        print(f"[HF BUCKET WARNING]: Failed to upload {local_file_path} -> {str(e)}")


def background_syllabus_pipeline(course_id: int, file_path: str, course_name: str):
    db: Session = SessionLocal()
    try:
        all_text_chunks = break_pdf_into_chunks(file_path)
        if not all_text_chunks:
            print(f"[SYLLABUS BACKGROUND ERROR]: Empty text in course ID {course_id}")
            return
        seen_sections = set()
        seen_lessons = set()

        for current_chunk in all_text_chunks:
            time.sleep(2.0)

            json_response = get_sections_and_lessons(current_chunk)

            for item in json_response.get("sections", []):
                section_name = item.get("title", "Untitled Section").strip()
                section_unique_key = section_name.lower()

                if section_unique_key not in seen_sections:
                    sec_vector_values = get_vector_list(section_name)
                    new_section_row = models.Section(
                        title=section_name,
                        course_id=course_id,
                        section_embedding=sec_vector_values,
                    )
                    db.add(new_section_row)
                    db.flush()
                    seen_sections.add(section_unique_key)
                else:
                    new_section_row = (
                        db.query(models.Section)
                        .filter(
                            models.Section.course_id == course_id,
                            models.Section.title.ilike(section_name),
                        )
                        .first()
                    )

                for single_lesson in item.get("lessons", []):
                    if isinstance(single_lesson, dict):
                        lesson_name = single_lesson.get("title", "Untitled Topic").strip()
                    else:
                        lesson_name = str(single_lesson).strip()
                    
                    if not lesson_name or not new_section_row:
                        continue
                        
                    lesson_unique_key = f"{new_section_row.id}::{lesson_name.lower()}"
                    if lesson_unique_key not in seen_lessons:
                        les_vector_values = get_vector_list(lesson_name)
                        new_lesson_row = models.Lesson(
                            title=lesson_name,
                            content=lesson_name,
                            section_id=new_section_row.id,
                            lesson_embedding=les_vector_values,
                        )
                        db.add(new_lesson_row)
                        db.flush()
                        seen_lessons.add(lesson_unique_key)

        db.commit()

        safe_course_title = re.sub(r'[^a-zA-Z0-9_]', '_', course_name)
        remote_syllabus_path = f"syllabus/{safe_course_title}_{course_id}.pdf"
        upload_file_to_hf_bucket(file_path, remote_syllabus_path)

    except Exception as error_msg:
        db.rollback()
        print(f"[SYLLABUS PIPELINE EXCEPTION]: {str(error_msg)}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)
        db.close()


def setup_syllabus_endpoints(app):
    app.include_router(router)

@router.post("/process-syllabus", status_code=status.HTTP_202_ACCEPTED)
async def syllabus_processing(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...), 
    db: Session = Depends(get_db)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF document.")
    
    temp_file_name = f"temp_{int(time.time())}_{file.filename}"
    with open(temp_file_name, "wb") as local_disk_file:
        shutil.copyfileobj(file.file, local_disk_file)
    try:
        initial_chunks = break_pdf_into_chunks(temp_file_name)
        if not initial_chunks:
            if os.path.exists(temp_file_name):
                os.remove(temp_file_name)
            raise HTTPException(status_code=400, detail="Could not extract text content from the PDF.")

        course_name = get_course_title(initial_chunks[0])
        course_vector_values = get_vector_list(course_name)
        new_course_row = models.Course(
            title=course_name, 
            course_embedding=course_vector_values
        )
        db.add(new_course_row)
        db.commit()
        db.refresh(new_course_row)

        background_tasks.add_task(
            background_syllabus_pipeline, 
            new_course_row.id, 
            temp_file_name, 
            course_name
        )

        return {
            "status": "processing",
            "message": "Syllabus uploaded successfully. Processing has started in the background.",
            "course_id": new_course_row.id,
            "course_title": course_name
        }

    except HTTPException as http_ex:
        raise http_ex
    except Exception as general_err:
        if os.path.exists(temp_file_name):
            os.remove(temp_file_name)
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Syllabus upload error: {str(general_err)}")


@router.get("/syllabus/{course_id}")
async def get_syllabus_data(course_id: int, db: Session = Depends(get_db)):
    course = db.query(models.Course).filter(models.Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail=f"Course with ID '{course_id}' not found.")

    sections = db.query(models.Section).filter(models.Section.course_id == course_id).all()
    
    if not sections:
        return {
            "status": "processing",
            "message": f"Syllabus for course '{course.title}' is still parsing or has not parsed yet.",
            "data": {
                "course_id": course.id,
                "course_title": course.title,
                "sections": []
            }
        }

    structured_sections = []
    for sec in sections:
        lessons = db.query(models.Lesson).filter(models.Lesson.section_id == sec.id).all()
        structured_sections.append({
            "title": sec.title,
            "lessons": [les.title for les in lessons]
        })

    return {
        "status": "completed",
        "data": {
            "course_id": course.id,
            "course_title": course.title,
            "sections": structured_sections
        }
    }