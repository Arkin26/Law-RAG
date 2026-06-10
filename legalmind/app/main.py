from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from sqlalchemy import text

from app.config import get_settings
from app.database import engine
from app.logging_config import configure_logging
from app.middleware import RequestLoggingMiddleware
from app.routers import cases, documents, health, query
from app.services.embedder import init_embedder
from app.services.reranker import init_reranker
from app.services.vector_store import ensure_hybrid_collection, ensure_payload_indexes

configure_logging()
settings = get_settings()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting LegalMind API (environment={})", settings.environment)

    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    logger.info("PostgreSQL connected")

    ensure_hybrid_collection()
    ensure_payload_indexes()
    logger.info("Qdrant connected")

    init_embedder()
    logger.info("Embedding model loaded")

    if settings.low_memory_mode:
        logger.info("Low-memory mode: skipping cross-encoder reranker")
    else:
        init_reranker()
        logger.info("Reranker model loaded")

    yield

    await engine.dispose()
    logger.info("LegalMind API shutdown complete")


app = FastAPI(
    title="LegalMind RAG API",
    description="Legal document RAG API with hybrid search and citations",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error on {}", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_ui():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


app.include_router(health.router)
app.include_router(cases.router)
app.include_router(documents.router)
app.include_router(query.router)
