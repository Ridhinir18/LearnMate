# LearnMate - AI Learning Assistant

LearnMate is a backend + simple web page that can be added to any Learning Management System (LMS).
Teachers upload study material and students learn from it with the help of AI.

## Features
1. **Doubt Solver** - the teacher uploads a syllabus, notes, a PDF or a YouTube link.
   The text is converted into embeddings and stored in PostgreSQL (pgvector).
   A student asks a question and gets an answer from the teacher's material.
   If the material does not have the answer, the AI answers from general knowledge and the page says so.
2. **Test Series** - upload a PDF, DOCX, TXT, CSV or XLSX file. The questions are extracted
   and returned as JSON (options, right answer, explanation). Maths is written in LaTeX.
3. **Mind Map** - paste a syllabus and get a tree-shaped learning roadmap.
   Each topic can have a link to the notes or test of that topic.

## Tech stack
Python, FastAPI, PostgreSQL + pgvector, SQLAlchemy, Sentence-Transformers (embeddings),
free LLM APIs (Groq with automatic fallback to Google Gemini free models), HTML, CSS, JavaScript, KaTeX.

## Folder structure
```
learnmate/
  app.py              main FastAPI app
  asgi.py             starts the server
  database.py         database connection
  llm_helper.py       one function to call the LLM, with free backup providers
  doubt_solver/       courses, lessons, document / YouTube processing, question answering
  test_series/        question extraction from files
  mind_map/           mind map generation and layout
  static/index.html   simple web page
```

## Run it
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill your values (database URL, LLM keys, secret word).
3. `uvicorn app:app --reload`
4. Open `http://127.0.0.1:8000/` (page) or `/docs` (API testing page).
