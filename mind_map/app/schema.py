from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class RawMindMapNode(BaseModel):
    id: str
    label: str
    description: str
    parentId: Optional[str] = None


class MindMapResponse(BaseModel):
    topic: str
    nodes: List[RawMindMapNode]


class GenerationRequest(BaseModel):
    content: str
    # optional: {"Algebra": "https://link-of-notes"}  -> node having word Algebra gets a link
    links: Optional[Dict[str, str]] = None


class ExportRequest(BaseModel):
    topic: str
    data: Dict[str, Any]          # the same "data" we sent: {"nodes": [...], "edges": [...]}
    base_url: str = ""            # example http://127.0.0.1:8000  (to make links work inside the PDF)
