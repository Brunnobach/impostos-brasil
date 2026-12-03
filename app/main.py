from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import router as api_router
from app.config import DISCLAIMER, get_settings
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
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(api_router)
    app.include_router(web_router)
    return app


app = create_app()
