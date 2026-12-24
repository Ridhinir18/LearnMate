from fastapi import APIRouter
from sqlalchemy.orm import Session
from database import get_db, DB
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas
router = APIRouter(tags=["courses"])
@router.post("/bulk-courses")
def add_many_courses(
    data: schemas.BulkCourseCreate, db: DB
):
    all_courses = [models.Course(title=item.title) for item in data.courses]
    db.add_all(all_courses)
    db.commit()
    return {"message": f"Successfully added {len(all_courses)} courses"}