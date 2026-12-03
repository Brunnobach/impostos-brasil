from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from app.config import DISCLAIMER, get_settings
from app.deps import QueryService, get_query_service
from app.rag.generate import excerpt
from app.schemas import MAX_QUESTION_CHARS, QueryResponse, SourceFilter

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def render_answer(result: QueryResponse) -> Markup:
    cited = {item.index: item for item in result.citations}
    escaped = str(escape(result.answer))

    def _replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        citation = cited.get(index)
        if citation is None:
            return match.group(0)
        return (
            f'<button type="button" class="cite" data-cite="{index}" '
            f'hx-get="/dispositivo/{citation.id}" hx-target="#drawer-body" '
            f'hx-swap="innerHTML" onclick="document.getElementById(\'drawer\').showModal()" '
            f'title="{escape(citation.citation_path)}">[{index}]</button>'
        )

    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    html = re.sub(r"\[(\d+)\]", _replace, html)
    out: list[str] = []
    para: list[str] = []
    items: list[str] = []

    table: list[str] = []

    def flush_table() -> None:
        if not table:
            return
        rows = [
            [c.strip() for c in r.strip().strip("|").split("|")]
            for r in table
            if not re.match(r"^\|?\s*:?-{2,}", r)
        ]
        html_t = '<div class="table-wrap"><table class="answer-table">'
        for i, cells in enumerate(rows):
            tag = "th" if i == 0 else "td"
            html_t += "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
        out.append(html_t + "</table></div>")
        table.clear()

    def flush() -> None:
        if para:
            out.append("<p>" + "<br>".join(para) + "</p>")
            para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
            items.clear()

    for line in html.split("\n"):
        text = line.strip()
        bullet = re.match(r"^[-•*]\s+(.*)$", text)
        if text.startswith("|"):
            flush()
            table.append(text)
            continue
        flush_table()
        heading = re.match(r"^#{1,4}\s+(.*)$", text)
        if heading:
            flush()
            out.append(f"<h3>{heading.group(1)}</h3>")
        elif not text:
            flush()
        elif bullet:
            if para:
                flush()
            items.append(bullet.group(1))
        else:
            if items:
                flush()
            para.append(text)
    flush()
    flush_table()
    return Markup("".join(out))


def safe_url(value: object) -> str:
    """Só http(s): impede javascript:/data: em links vindos do banco."""
    url = str(value or "")
    return url if re.match(r"^https?://", url, re.IGNORECASE) else "#"


templates.env.filters["render_answer"] = render_answer
templates.env.filters["safe_url"] = safe_url

router = APIRouter()

EXAMPLE_QUESTIONS = [
    "O que é o IBS?",
    "O que é o split payment?",
    "O que é a alíquota de referência?",
    "O que diz o art. 156-A?",
    "Quando o ICMS e o ISS são extintos?",
    "Como funciona o cashback do IBS e da CBS?",
]


def _template_context(request: Request, **extra: object) -> dict[str, object]:
    settings = get_settings()
    context: dict[str, object] = {
        "request": request,
        "disclaimer": DISCLAIMER,
        "support_url": settings.support_url,
        "support_label": settings.support_label,
        "support_enabled": settings.support_enabled,
        "examples": EXAMPLE_QUESTIONS,
        "source": "all",
        "question": "",
        "lookup_q": "",
    }
    context.update(extra)
    return context


def _render(request: Request, name: str, **extra: object) -> HTMLResponse:
    return templates.TemplateResponse(request, name, _template_context(request, **extra))


@router.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return _render(request, "index.html")


@router.post("/", response_class=HTMLResponse)
def index_submit(
    request: Request,
    question: str = Form(..., min_length=3, max_length=MAX_QUESTION_CHARS),
    source: SourceFilter = Form("all"),
    service: QueryService = Depends(get_query_service),
) -> HTMLResponse:
    result = service.query(question, source)
    return _render(request, "index.html", question=question, source=source, result=result)


@router.post("/ask", response_class=HTMLResponse)
def ask_partial(
    request: Request,
    question: str = Form(..., min_length=3, max_length=MAX_QUESTION_CHARS),
    source: SourceFilter = Form("all"),
    service: QueryService = Depends(get_query_service),
) -> HTMLResponse:
    result = service.query(question, source)
    return _render(request, "_answer.html", question=question, source=source, result=result)


@router.get("/dispositivo/{provision_id}", response_class=HTMLResponse)
def provision_partial(
    request: Request,
    provision_id: int,
    service: QueryService = Depends(get_query_service),
) -> HTMLResponse:
    doc = service.get_provision(provision_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Dispositivo não encontrado.")
    return _render(
        request,
        "_provision.html",
        provision=doc,
        excerpt=excerpt(doc.body, 1200),
    )


@router.get("/consultar", response_class=HTMLResponse)
def lookup(
    request: Request,
    q: str = Query(default=""),
    source: SourceFilter = Query(default="all"),
    service: QueryService = Depends(get_query_service),
) -> HTMLResponse:
    hits = service.lookup(q, source=source, limit=30) if q.strip() else []
    return _render(request, "lookup.html", lookup_q=q, source=source, hits=hits)


@router.get("/sobre", response_class=HTMLResponse)
def about(request: Request) -> HTMLResponse:
    return _render(request, "about.html")
