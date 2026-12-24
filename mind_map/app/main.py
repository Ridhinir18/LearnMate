import re
import socket
import ipaddress
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import urlparse, urljoin

import httpx
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import Response

from doubt_solver.app.views.YoutubeProcessing import run_api_fetch
from doubt_solver.app.views.Query import get_youtube_id
from test_series.uploads.upload import extract_text_from_bytes
from mind_map.app.schema import ExportRequest
from mind_map.app.layout import compute_tree_positions
from mind_map.app.pdf_export import make_mindmap_pdf
from mind_map.app.roadmap import make_roadmap

router = APIRouter(
    prefix="/mindmap",
    tags=["Mindmap"]
)

MAX_TEXT_CHARS = 60000          # very long text is cut, to keep the roadmap fast


# ------------------------------------------------------------------
#  1. Get the text from the different inputs
# ------------------------------------------------------------------

class PageTextReader(HTMLParser):
    """Takes only the visible text from a web page."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "nav", "footer", "header"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "nav", "footer", "header") and self.skip > 0:
            self.skip -= 1

    def handle_data(self, data):
        if self.skip == 0 and data.strip():
            self.parts.append(data.strip())


def check_url_is_safe(url: str):
    """
    Safety: the server must not open private addresses (like localhost or
    the home network), because a user could use that to steal data.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Web link must start with http:// or https://")

    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="Could not find this web address.")

    for item in addresses:
        ip = ipaddress.ip_address(item[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise HTTPException(status_code=400, detail="This web address is not allowed.")


def get_text_from_web(url: str) -> str:
    current_url = url
    for _ in range(4):                      # follow at most 3 redirects, checking each one
        check_url_is_safe(current_url)
        try:
            response = httpx.get(current_url, timeout=15, follow_redirects=False,
                                 headers={"User-Agent": "LearnMate/1.0"})
        except Exception:
            raise HTTPException(status_code=400, detail="Could not open the web link.")

        if response.status_code in (301, 302, 303, 307, 308) and "location" in response.headers:
            current_url = urljoin(current_url, response.headers["location"])
            continue

        if response.status_code != 200:
            raise HTTPException(status_code=400, detail=f"The web page gave error {response.status_code}.")

        reader = PageTextReader()
        reader.feed(response.text[:2_000_000])
        return re.sub(r"\s+", " ", " ".join(reader.parts)).strip()

    raise HTTPException(status_code=400, detail="Too many redirects in the web link.")


def get_text_from_youtube(youtube_url: str) -> str:
    video_id = get_youtube_id(youtube_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="This is not a valid YouTube link.")
    try:
        transcript = run_api_fetch(video_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not get the video transcript: {str(e)[:150]}")
    if not transcript:
        raise HTTPException(status_code=400, detail="This video has no transcript.")
    return transcript


# ------------------------------------------------------------------
#  2. The API endpoints
# ------------------------------------------------------------------

@router.post("/generate")
def generate_roadmap(
    source_type: str = Form("file"),          # "file", "youtube" or "web"
    youtube_url: str = Form(""),
    web_link: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    """
    Takes ONE input (a syllabus file, a YouTube link or a web page link)
    and makes a study roadmap tree. No AI model is used here, only NLP.
    """
    title = ""

    if source_type == "youtube":
        if not youtube_url.strip():
            raise HTTPException(status_code=400, detail="Please paste a YouTube link.")
        text = get_text_from_youtube(youtube_url.strip())
        title = "YouTube video"

    elif source_type == "web":
        if not web_link.strip():
            raise HTTPException(status_code=400, detail="Please paste a web page link.")
        text = get_text_from_web(web_link.strip())
        title = "Web page"

    else:
        if file is None or not file.filename:
            raise HTTPException(status_code=400, detail="Please choose a syllabus file.")
        ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext not in ("pdf", "docx", "txt", "csv", "xlsx"):
            raise HTTPException(status_code=400, detail="File type not supported. Use PDF, DOCX, TXT, CSV or XLSX.")
        try:
            text = extract_text_from_bytes(file.file.read(), file.filename)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Could not read the file: {str(e)[:150]}")
        title = file.filename.rsplit(".", 1)[0].replace("_", " ")

    if not text or not text.strip():
        raise HTTPException(status_code=422, detail="No readable text found (a scanned PDF has only pictures).")

    note = ""
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
        note = "The input was very long, so only the first part was used."

    result = make_roadmap(text, title)
    if not result["nodes"]:
        raise HTTPException(status_code=422, detail="Could not find topics in this text. Try a clearer syllabus.")

    return {
        "status": "success",
        "topic": result["topic"],
        "note": note or result["note"],
        "data": compute_tree_positions(result["nodes"]),
    }


@router.post("/export-pdf")
def export_pdf(request: ExportRequest):
    """Makes a PDF picture of the roadmap tree."""
    try:
        pdf_bytes = make_mindmap_pdf(
            request.topic,
            request.data.get("nodes", []),
            request.data.get("edges", []),
            request.base_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="study_roadmap.pdf"'},
    )
