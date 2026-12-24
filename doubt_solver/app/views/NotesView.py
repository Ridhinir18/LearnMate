
import html
from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from database import DB
from doubt_solver.app import models
from .SyllabusProcessing import get_vector_list

router = APIRouter(tags=["Notes"])


@router.get("/notes/view", response_class=HTMLResponse)
def view_notes(db: DB, topic: str, file: str = ""):
    topic = topic.strip()[:200]
    query_vector = get_vector_list(topic)

    query = db.query(
        models.Document,
        models.Document.embedding.cosine_distance(query_vector).label("distance")
    )
    if file:
        query = query.filter(models.Document.filename == file)
    rows = query.order_by("distance").limit(5).all()

    # html.escape() makes the text safe to show on a page
    parts = []
    for row in rows:
        parts.append("<div class='card'>" + html.escape(row.Document.text_content) + "</div>")
    if not parts:
        parts.append("<p>No notes found for this topic.</p>")

    page = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Notes: {html.escape(topic)}</title>
<style>
 body {{ font-family: Arial, sans-serif; background:#f2f5fa; margin:0; color:#222; }}
 header {{ background:#2b4c7e; color:white; padding:14px 22px; }}
 main {{ max-width:850px; margin:18px auto; padding:0 14px; }}
 .card {{ background:white; padding:14px; border-radius:8px; margin-bottom:12px; white-space:pre-wrap; line-height:1.6; box-shadow:0 1px 4px rgba(0,0,0,.12); }}
 .small {{ color:#555; font-size:14px; }}
</style></head>
<body>
<header><h2 style="margin:0">Notes for: {html.escape(topic)}</h2></header>
<main>
<p class="small">File: {html.escape(file) if file else "all uploaded files"} &nbsp;|&nbsp; Best matching parts of the notes:</p>
{''.join(parts)}
</main></body></html>"""
    return HTMLResponse(page)
