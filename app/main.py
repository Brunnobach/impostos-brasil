from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import router as api_router
from app.config import DISCLAIMER, get_settings
from app.guard import GateError, SecurityMiddleware
from app.schemas import QUESTION_TOO_LONG, QUESTION_TOO_SHORT
from app.web.routes import router as web_router

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())
    if not settings.skip_db_init and settings.database_url.startswith("postgresql"):
        try:
            from app.corpus import load_fixture_corpora
            from app.db import get_session_factory, init_db
            from ingest.store import persist_corpus, provision_count

            init_db()
            from app.rag.cache import ensure_cache_table

            ensure_cache_table()
            if settings.auto_ingest:
                session = get_session_factory()()
                try:
                    if provision_count(session) == 0:
                        logger.info("Corpus vazio; ingerindo fixtures...")
                        for parsed in load_fixture_corpora():
                            persist_corpus(session, parsed)
                        session.commit()
                except Exception:
                    session.rollback()
                    logger.exception("Falha ao ingerir fixtures na inicialização")
                finally:
                    session.close()
        except Exception:
            logger.exception("Banco indisponível na inicialização; a UI sobe mesmo assim")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Impostos Brasil",
        description=(
            "Pesquisa legislativa da Reforma Tributária (EC 132/2023 e LC 214/2025: "
            f"IBS, CBS e Imposto Seletivo). {DISCLAIMER}"
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(SecurityMiddleware)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        for err in exc.errors():
            typ = err.get("type", "")
            ctx = err.get("ctx") or {}
            if typ == "string_too_long" or ctx.get("max_length") == 600:
                return JSONResponse({"detail": QUESTION_TOO_LONG}, status_code=422)
            if typ == "string_too_short" or ctx.get("min_length") == 3:
                return JSONResponse({"detail": QUESTION_TOO_SHORT}, status_code=422)
        return JSONResponse(
            {
                "detail": (
                    "Não foi possível processar a pergunta. "
                    "Verifique o texto e tente novamente."
                )
            },
            status_code=422,
        )

    @app.exception_handler(GateError)
    async def _gate_error(_request: Request, exc: GateError) -> JSONResponse:
        return JSONResponse(
            {"detail": exc.message},
            status_code=exc.status,
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Erro não tratado", exc_info=exc)
        return JSONResponse({"detail": "Erro interno. Tente novamente."}, status_code=500)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(api_router)
    app.include_router(web_router)
    return app


app = create_app()
