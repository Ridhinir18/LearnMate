from fastapi import APIRouter
from sqlalchemy.orm import Session
from database import get_db, DB
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas
router = APIRouter( tags=["lessons"])
@router.post("/bulk-lessons")
def add_many_lessons(
    data: schemas.BulkLessonCreate, db: DB
):
    all_lessons = [
        models.Lesson(
            title=item.title, content=item.content, section_id=item.section_id
        )
        for item in data.lessons
    ]
    db.add_all(all_lessons)
    db.commit()
    return {"message": f"Successfully added {len(all_lessons)} lessons"}