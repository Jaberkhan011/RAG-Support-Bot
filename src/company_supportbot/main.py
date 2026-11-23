"""Application entry point: uvicorn company_supportbot.main:app --reload."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.api.routes_core import router as core_router
from company_supportbot.api.routes_documents import router as documents_router
from company_supportbot.api.routes_eval import router as eval_router
from company_supportbot.ingestion.indexing import load_corpus

app = FastAPI(title="Company SupportBot", version="2.0.0")

app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
app.include_router(core_router)
app.include_router(documents_router)
app.include_router(eval_router)


@app.on_event("startup")
def startup():
    # Qwen stays lazy-loaded until the first local generation.
    models.load_embedding_only()
    load_corpus()
