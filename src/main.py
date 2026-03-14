"""
FastAPI application entry point for Enterprise Document Intelligence.

Configures the ASGI application with lifespan management, CORS middleware,
request logging, global exception handling, and mounts all API routes
under the /api/v1 prefix.

Run with:
    uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
"""

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.api.schemas import ErrorResponse
from src.config.settings import get_settings
from src.embeddings.embedding_model import get_embedding_model
from src.utils.logger import logger
from src.vectorstore.faiss_store import get_faiss_store


# ============================================================
# LIFESPAN — Startup & Shutdown
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manage application startup and shutdown lifecycle.

    On startup: creates data directories, loads the FAISS index from disk
    (if persisted), and warms up the embedding model.
    On shutdown: persists the FAISS index to disk.

    Args:
        app: The FastAPI application instance.

    Yields:
        Control to the application for the duration of its lifetime.
    """
    # ---- STARTUP ----
    settings = get_settings()

    # Ensure data directories exist
    settings.docs_abs_path.mkdir(parents=True, exist_ok=True)
    settings.faiss_index_abs_path.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Data directories ready | docs={} index={}",
        settings.docs_abs_path,
        settings.faiss_index_abs_path,
    )

    # Load FAISS index (constructor auto-loads from disk if files exist)
    store = get_faiss_store()
    logger.info(
        "FAISS store initialized | vectors={} initialized={}",
        store.total_vectors,
        store.is_initialized,
    )

    # Warm up embedding model (downloads on first run, loads into memory)
    embedding_model = get_embedding_model()
    embedding_model.encode(["warmup"])
    logger.info(
        "Embedding model warmed up | model={} dimension={}",
        embedding_model.model_name,
        embedding_model.dimension,
    )

    logger.info("Enterprise Document Intelligence API started")

    yield

    # ---- SHUTDOWN ----
    store = get_faiss_store()
    if store.is_initialized:
        store._save_to_disk()
        logger.info(
            "FAISS index saved on shutdown | vectors={}", store.total_vectors
        )

    logger.info("Shutting down, index saved")


# ============================================================
# APPLICATION FACTORY
# ============================================================


settings = get_settings()

app = FastAPI(
    title="Enterprise Document Intelligence API",
    version="1.0.0",
    description=(
        "Production RAG system for contextual Q&A over enterprise documents. "
        "Upload PDF, DOCX, or TXT files and ask natural language questions. "
        "Answers are grounded in the uploaded document corpus using "
        "retrieval-augmented generation with FAISS and Ollama."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ============================================================
# MIDDLEWARE
# ============================================================


# CORS — allow all origins in development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> JSONResponse:
    """
    Log every incoming HTTP request with method, path, status, and duration.

    Args:
        request: The incoming FastAPI Request object.
        call_next: The next middleware or route handler in the chain.

    Returns:
        The response from the downstream handler.
    """
    start_time = time.perf_counter()

    response = await call_next(request)

    duration_ms = (time.perf_counter() - start_time) * 1000

    logger.info(
        "{method} {path} | status={status} | duration={duration:.2f}ms",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration=duration_ms,
    )

    return response


# ============================================================
# GLOBAL EXCEPTION HANDLER
# ============================================================


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch all unhandled exceptions and return a structured JSON error response.

    Prevents stack traces from leaking to API consumers while logging
    the full error server-side for debugging.

    Args:
        request: The incoming request that triggered the exception.
        exc: The unhandled exception.

    Returns:
        A 500 JSONResponse with ErrorResponse body.
    """
    logger.error(
        "Unhandled exception | method={} path={} error={}",
        request.method,
        request.url.path,
        str(exc),
    )

    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_server_error",
            detail="An unexpected error occurred. Please try again later.",
            status_code=500,
        ).model_dump(),
    )


# ============================================================
# ROUTE MOUNTING
# ============================================================


# Mount all API routes under /api/v1
app.include_router(router, prefix="/api/v1")


# Mount static files for optional frontend access to uploaded documents
try:
    settings.docs_abs_path.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/files",
        StaticFiles(directory=str(settings.docs_abs_path)),
        name="documents",
    )
except Exception as e:
    logger.warning("Could not mount static files directory | error={}", str(e))


# ============================================================
# ROOT ENDPOINT
# ============================================================


@app.get("/", tags=["Root"], summary="API root")
async def root() -> dict[str, str]:
    """
    Root endpoint returning API information and documentation links.

    Returns:
        A dict with the API name, version, and links to docs.
    """
    return {
        "name": "Enterprise Document Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/api/v1/health",
    }
