import os
import re
import time
import asyncio
from fastapi import APIRouter, HTTPException, BackgroundTasks, status
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from llm_helper import ask_llm
from youtube_transcript_api import YouTubeTranscriptApi as YTService
from database import get_db, DB, SessionLocal
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas
from .SyllabusProcessing import my_workers, get_vector_list, upload_file_to_hf_bucket

router = APIRouter(tags=["youtube"])

def generate_notes_from_text(transcript_content: str) -> str:
    block_size = 4500
    my_chunks = []
    for i in range(0, len(transcript_content), block_size):
        my_chunks.append(transcript_content[i : i + block_size])
    if len(my_chunks) > 4:
        my_chunks = my_chunks[:4]
    saved_notes_blocks = []
    
    for index_num, data_chunk in enumerate(my_chunks):
        prompt = f"""
You are an expert academic research assistant. Analyze this section ({index_num + 1}/{len(my_chunks)}) of an educational lecture transcript.
Provide highly detailed study notes in clean Markdown layout. 
CRITICAL LANGUAGE RULE:
- Your output MUST be written entirely in English. 
- If the input transcript is in Hindi or Hinglish, translate the core technical concepts and explanations cleanly into professional English.
Focus strictly on definitions, core concepts, algorithms, or code paradigms mentioned.
Do not add introductory fluff like "In this segment...".
TRANSCRIPT FRAGMENT:
{data_chunk}
"""
        messages = [
            {"role": "system", "content": "You output dense technical study notes in markdown."},
            {"role": "user", "content": prompt},
        ]
        try:
            note_text = ask_llm(messages, temperature=0.2, max_tokens=1500)
        except Exception:
            time.sleep(5.0)
            note_text = ask_llm(messages, temperature=0.2, max_tokens=1500)
        saved_notes_blocks.append(note_text)
    return "\n\n---\n\n".join(saved_notes_blocks)


def run_api_fetch(yt_id: str) -> str:
    yt_service_tool = YTService()
    raw_lines = None
    try:
        available_scripts = yt_service_tool.list(yt_id)
        picked_script = available_scripts.find_transcript(["en", "hi"])
        raw_lines = picked_script.fetch()
    except Exception:
        try:
            raw_lines = yt_service_tool.fetch(yt_id)
        except Exception as inner_error:
            raise inner_error

    if not raw_lines:
        return ""

    extracted_texts = []
    for item in raw_lines:
        if isinstance(item, dict) and "text" in item:
            extracted_texts.append(item["text"])
        elif hasattr(item, "text"):
            extracted_texts.append(item.text)

    joined_string = " ".join(extracted_texts)
    return re.sub(r"\s+", " ", joined_string).strip()

async def bg_youtube_pipeline(yt_id: str, video_url: str, section_id: int = None):
    db_session: Session = SessionLocal()
    try:
        my_loop = asyncio.get_event_loop()
        full_transcript_text = await my_loop.run_in_executor(
            my_workers, run_api_fetch, yt_id
        )
        if not full_transcript_text:
            return
        all_markdown_notes = await my_loop.run_in_executor(
            my_workers, generate_notes_from_text, full_transcript_text
        )

        notes_vector_values = await my_loop.run_in_executor(
            my_workers, get_vector_list, all_markdown_notes
        )

        if hasattr(models, 'VideoSummary'):
            existing_row = db_session.query(models.VideoSummary).filter(
                models.VideoSummary.video_id == yt_id
            ).first()

            if existing_row:
                existing_row.raw_transcript = full_transcript_text
                existing_row.detailed_notes = all_markdown_notes
                existing_row.summary_embedding = notes_vector_values
            else:
                new_summary_row = models.VideoSummary(
                    video_id=yt_id,
                    video_url=video_url,
                    raw_transcript=full_transcript_text,
                    detailed_notes=all_markdown_notes,
                    summary_embedding=notes_vector_values,
                )
                db_session.add(new_summary_row)
        else:
            fallback_section_id = section_id
            if not fallback_section_id:
                any_section = db_session.query(models.Section).first()
                fallback_section_id = any_section.id if any_section else 1

            new_summary_row = models.Lesson(
                title=f"AI Video Notes ({yt_id})",
                content=all_markdown_notes,
                section_id=fallback_section_id,
                lesson_embedding=notes_vector_values
            )
            db_session.add(new_summary_row)

        db_session.commit()

        local_notes_file = f"notes_{yt_id}.md"
        with open(local_notes_file, "w", encoding="utf-8") as nf:
            nf.write(all_markdown_notes)

        await my_loop.run_in_executor(
            None, upload_file_to_hf_bucket, local_notes_file, f"youtube_notes/YT_{yt_id}.md"
        )

        if os.path.exists(local_notes_file):
            os.remove(local_notes_file)

    except Exception as exc:
        db_session.rollback()
        print(f"[YouTube Pipeline Error] Failed to process video {yt_id}: {str(exc)}")
    finally:
        db_session.close()


@router.post("/process-youtube", status_code=status.HTTP_202_ACCEPTED)
async def youtube_processing(
    payload: schemas.YouTubeProcessRequest,
    background_tasks: BackgroundTasks,
    db: DB
):
    regex_pattern = r"(?:v=|\/shorts\/|\/embed\/|\/live\/|\/v\/|youtu\.be\/|\/v=|^)([a-zA-Z0-9_-]{11})"
    regex_match = re.search(regex_pattern, payload.url.strip())
    if not regex_match:
        raise HTTPException(status_code=400, detail="The provided link does not match a valid YouTube URL format.")
    
    yt_id = regex_match.group(1)
    if hasattr(models, 'VideoSummary'):
        existing = db.query(models.VideoSummary).filter(models.VideoSummary.video_id == yt_id).first()
        if not existing:
            placeholder = models.VideoSummary(
                video_id=yt_id,
                video_url=payload.url,
                raw_transcript="PROCESSING",
                detailed_notes="PROCESSING",
                summary_embedding=None
            )
            try:
                db.add(placeholder)
                db.commit()
            except IntegrityError:
                db.rollback()

    fallback_sec_id = getattr(payload, 'section_id', None)
    background_tasks.add_task(bg_youtube_pipeline, yt_id, payload.url, fallback_sec_id)

    return {
        "status": "processing",
        "video_id": yt_id
    }

@router.get("/youtube-notes/{video_id}")
async def get_youtube_notes(video_id: str, db: DB):
    if hasattr(models, 'VideoSummary'):
        record = db.query(models.VideoSummary).filter(models.VideoSummary.video_id == video_id).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"No job or processing record found for video ID '{video_id}'.")
        
        if record.detailed_notes and record.detailed_notes != "PROCESSING":
            return {
                "status": "completed",
                "video_id": video_id,
                "summary": record.detailed_notes
            }
        else:
            return {
                "status": "processing",
                "video_id": video_id
                
            }
    else:
        record = db.query(models.Lesson).filter(models.Lesson.title == f"AI Video Notes ({video_id})").first()
        if not record or not record.content or record.content == "PROCESSING":
            return {
                "status": "processing",
                "video_id": video_id
            }
        
        return {
            "status": "completed",
            "video_id": video_id,
            "summary": record.content
        }