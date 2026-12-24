import os
import re
import shutil
import asyncio
import pdfplumber
from typing import List
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, status
from sqlalchemy.orm import Session

from database import get_db
from doubt_solver.app import models
from .SyllabusProcessing import get_vector_list, upload_file_to_hf_bucket, my_workers

router = APIRouter(tags=["Content upload"])

router = APIRouter(tags=["Content upload"])


def extract_and_chunk_pdf(pdf_path: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    full_extracted_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_extracted_text += text + "\n"

    full_extracted_text = re.sub(r"[ \t]+", " ", full_extracted_text).strip()
    text_length = len(full_extracted_text)

    if not full_extracted_text:
        return []

    if text_length <= chunk_size:
        return [full_extracted_text]

    chunks = []
    start_cursor = 0
    while start_cursor < text_length:
        end_cursor = min(start_cursor + chunk_size, text_length)
        text_segment = full_extracted_text[start_cursor:end_cursor].strip()
        if text_segment:
            chunks.append(text_segment)
        start_cursor += (chunk_size - overlap)

    return chunks


@router.post("/upload-pdf", status_code=status.HTTP_201_CREATED)
async def pdf_upload(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Invalid format. Please upload a valid PDF document."
        )

    saved_file_name = f"sandbox_temp_{file.filename}"

    try:
        with open(saved_file_name, "wb") as local_disk_file:
            shutil.copyfileobj(file.file, local_disk_file)
        loop = asyncio.get_running_loop()
        text_blocks = await loop.run_in_executor(
            my_workers, extract_and_chunk_pdf, saved_file_name
        )

        if not text_blocks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, 
                detail="This document contains no readable text layers (scanned or image-based PDF)."
            )

        documents_to_insert = []
        for block in text_blocks:
            math_vector = get_vector_list(block)
            documents_to_insert.append(
                models.Document(
                    filename=file.filename,
                    text_content=block,
                    embedding=math_vector
                )
            )

        db.add_all(documents_to_insert)
        db.commit()
        clean_name = re.sub(r'[^a-zA-Z0-9_.]', '_', file.filename)
        remote_hf_path = f"Content_upload/{clean_name}"

        await loop.run_in_executor(
            my_workers, upload_file_to_hf_bucket, saved_file_name, remote_hf_path
        )

        return {
            "status": "Success",
            "filename": file.filename,
            "chunks_generated": len(text_blocks),
            "message": "File processed, vector embeddings calculated, and stored successfully."
        }

    except HTTPException as http_err:
        db.rollback()
        raise http_err
    except Exception as err:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail=f"File Pipeline Exception: {str(err)}"
        )
    finally:
        if os.path.exists(saved_file_name):
            os.remove(saved_file_name)