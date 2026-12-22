"""Application entry point: uvicorn company_supportbot.main:app --reload."""

import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.state import state
from company_supportbot.api.routes_core import router as core_router
from company_supportbot.api.routes_documents import router as documents_router
from company_supportbot.api.routes_eval import router as eval_router
from company_supportbot.ingestion.indexing import load_corpus

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if config.ENVIRONMENT == "production" and not config.API_AUTH_TOKEN:
        raise RuntimeError("API_AUTH_TOKEN is required when ENVIRONMENT=production.")
    models.load_embedding_only()
    load_corpus()
    try:
        yield
    finally:
        close = getattr(state.store, "close", None)
        if callable(close):
            close()


app = FastAPI(title="Company SupportBot", version="2.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Invalid request."})


@app.exception_handler(Exception)
async def internal_exception_handler(request: Request, exc: Exception):
    correlation_id = uuid4().hex
    logger.exception("Unhandled request error [correlation_id=%s]", correlation_id)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error.",
            "correlation_id": correlation_id,
        },
    )


if config.FRONTEND_DIST_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(config.FRONTEND_DIST_DIR / "assets")),
        name="frontend-assets",
    )
app.include_router(core_router)
app.include_router(documents_router)
app.include_router(eval_router)
