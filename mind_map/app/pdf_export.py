# pdf_export.py
# Draws the mind map as ONE big PDF page (boxes and lines). Link icons are clickable.

import io
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit

BOX_W = 190
BOX_H = 50
COLORS = ["#1f3a63", "#2f6db5", "#5b9bd5", "#8fb8e3", "#b9d3ef"]


def clean_text(text: str) -> str:
    """The built-in PDF font knows only English letters. Other letters become '?'."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def make_mindmap_pdf(topic: str, nodes: list, edges: list, base_url: str = "") -> bytes:
    if not nodes:
        raise ValueError("No nodes to draw")

    # depth of each node (root = 0) from the edges
    parent_of = {}
    for e in edges:
        parent_of[e["target"]] = e["source"]

    def depth_of(node_id):
        d = 0
        while node_id in parent_of and d < 50:
            node_id = parent_of[node_id]
            d += 1
        return d

    max_x = max(n["position"]["x"] for n in nodes)
    max_y = max(n["position"]["y"] for n in nodes)

    margin = 40
    title_space = 60
    page_w = max_x + BOX_W + margin * 2
    page_h = max_y + BOX_H + margin * 2 + title_space
    page_w = max(page_w, 420)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=(page_w, page_h))
    c.setTitle(clean_text(topic))

    # title
    c.setFont("Helvetica-Bold", 18)
    c.setFillColor(colors.HexColor("#1f3a63"))
    c.drawString(margin, page_h - 35, clean_text(topic)[:90])

    def box_position(node):
        x = margin + node["position"]["x"]
        y_top = page_h - title_space - margin - node["position"]["y"]
        return x, y_top - BOX_H          # left-bottom corner of the box

    by_id = {n["id"]: n for n in nodes}

    # 1. lines first (so boxes stay on top)
    c.setStrokeColor(colors.HexColor("#9fb3d1"))
    c.setLineWidth(1.4)
    for e in edges:
        if e["source"] in by_id and e["target"] in by_id:
            sx, sy = box_position(by_id[e["source"]])
            tx, ty = box_position(by_id[e["target"]])
            start_x, start_y = sx + BOX_W, sy + BOX_H / 2
            end_x, end_y = tx, ty + BOX_H / 2
            mid_x = (start_x + end_x) / 2
            path = c.beginPath()
            path.moveTo(start_x, start_y)
            path.curveTo(mid_x, start_y, mid_x, end_y, end_x, end_y)
            c.drawPath(path, stroke=1, fill=0)

    # 2. boxes
    for n in nodes:
        x, y = box_position(n)
        level = min(depth_of(n["id"]), len(COLORS) - 1)
        fill = colors.HexColor(COLORS[level])
        text_color = colors.white if level <= 2 else colors.HexColor("#1f3a63")

        c.setFillColor(fill)
        c.setStrokeColor(colors.HexColor("#1f3a63"))
        c.setLineWidth(0.6)
        c.roundRect(x, y, BOX_W, BOX_H, 8, stroke=1, fill=1)

        label = clean_text(n["data"]["label"])
        lines = simpleSplit(label, "Helvetica-Bold", 9.5, BOX_W - 16)[:3]
        c.setFillColor(text_color)
        c.setFont("Helvetica-Bold", 9.5)
        text_y = y + BOX_H / 2 + (len(lines) - 1) * 6 - 3
        for line in lines:
            c.drawString(x + 8, text_y, line)
            text_y -= 12

        link = n["data"].get("link")
        if link:
            url = link if link.startswith("http") else base_url.rstrip("/") + link
            c.setFont("Helvetica-Bold", 7.5)
            c.setFillColor(colors.HexColor("#ffd54f") if level <= 2 else colors.HexColor("#b00020"))
            c.drawRightString(x + BOX_W - 6, y + 5, "[ open notes ]")
            c.linkURL(url, (x + BOX_W - 70, y, x + BOX_W, y + 16), relative=0)

    c.showPage()
    c.save()
    return buffer.getvalue()
