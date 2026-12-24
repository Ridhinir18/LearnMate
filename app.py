import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from sqlalchemy import text
from dotenv import load_dotenv
from database import engine, Base

from doubt_solver.app.models import (
    Course_Model,
    Section_Model,
    Lesson_Model,
    VideoSummary_Model
)

from doubt_solver.app.views import (
    Course,
    Section,
    Lesson,
    SyllabusProcessing,
    YoutubeProcessing,
    DocumentProcessing,
    Query,
    NotesView
)
from mind_map.app.main import router as mindmap_router
from test_series.question_generate.questions import router as question_router

load_dotenv()

# pgvector must be switched on in the database once (needed on Neon / Supabase)
try:
    with engine.connect() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        connection.commit()
except Exception as e:
    print("Could not create vector extension (it may already exist):", e)

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="LearnMate API",
    version="1.0.0",
    swagger_ui_parameters={"persistAuthorization": True}
)

app.include_router(Course.router)
app.include_router(Section.router)
app.include_router(Lesson.router)
app.include_router(SyllabusProcessing.router)
app.include_router(YoutubeProcessing.router)
app.include_router(DocumentProcessing.router)
app.include_router(Query.router)
app.include_router(NotesView.router)
app.include_router(question_router)
app.include_router(mindmap_router)

app.mount("/ui", StaticFiles(directory="static", html=True), name="ui")


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse(url="/ui/")
