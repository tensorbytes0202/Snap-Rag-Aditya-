from app.core.env import load_root_env

# LangSmith reads LANGSMITH_TRACING / LANGSMITH_API_KEY / LANGSMITH_PROJECT
# straight from os.environ, but pydantic-settings only parses .env into
# `settings` without exporting it. Load .env into the environment first,
# before any module that is traced gets imported.
load_root_env()

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Configures logging (level from LOG_LEVEL, default INFO) as a side
# effect of import. Imported first and explicitly -- rather than left
# to whichever service module happens to import it transitively -- so
# it is deterministically configured once at process startup. Uses
# logging.basicConfig, which only ever touches the root logger's own
# handlers/format; it never reconfigures or disables uvicorn's
# "uvicorn"/"uvicorn.error"/"uvicorn.access" loggers, which manage
# their own handlers independently.
import app.core.logger  # noqa: F401

from app.core.config import settings
from app.core.lifespan import lifespan
from app.api.routes.query import router as query_router
from app.api.routes.upload import router as upload_router
from app.api.routes.chats import router as chats_router
from app.api.routes.auth import router as auth_router
from app.storage import StorageCorrupted, StorageDenied, StorageUnavailable


app = FastAPI(
    title="RAG Service",
    lifespan=lifespan,
)


# ==========================================================
# CORS
# ==========================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        origin.strip()
        for origin in settings.CORS_ORIGINS.split(",")
        if origin.strip()
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)


# ==========================================================
# Storage failures
# ==========================================================
#
# A failing or damaged store is reported as such. It is never turned into an
# empty answer (an empty chat, no documents), which would hide data loss.

_log = logging.getLogger("rag-service")


@app.exception_handler(StorageUnavailable)
@app.exception_handler(StorageDenied)
async def storage_unavailable(request: Request, exc: Exception):

    _log.error("Storage unavailable on %s %s: %s", request.method, request.url.path, type(exc).__name__)

    return JSONResponse(status_code=503, content={"detail": "Storage is temporarily unavailable."})


@app.exception_handler(StorageCorrupted)
async def storage_corrupted(request: Request, exc: StorageCorrupted):

    _log.error("Stored data is damaged on %s %s: %s", request.method, request.url.path, exc)

    return JSONResponse(status_code=500, content={"detail": "Stored data could not be read."})


# ==========================================================
# ROUTES
# ==========================================================

app.include_router(
    query_router
)

app.include_router(
    upload_router
)

app.include_router(
    chats_router
)

app.include_router(
    auth_router
)


# ==========================================================
# Health Check
# ==========================================================

@app.get("/")
def home():

    return {
        "service": "rag",
        "status": "running",
    }
