from fastapi import APIRouter
from sqlalchemy.orm import Session
from database import get_db, DB
from doubt_solver.app import models
import doubt_solver.app.schemas.schemas as schemas
router = APIRouter( tags=["sections"])
@router.post("/bulk-sections")
def add_many_sections(
    data: schemas.BulkSectionCreate, db: DB
):
    all_sections = [
        models.Section(title=item.title, course_id=item.course_id)
        for item in data.sections
    ]
    db.add_all(all_sections)
    db.commit()
    return {"message": f"Successfully added {len(all_sections)} sections"}