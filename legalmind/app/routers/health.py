from fastapi import APIRouter, Depends
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import engine, get_db
from app.models.case import Case
from app.models.document import Document
from app.models.query_log import QueryLog

router = APIRouter(tags=["health"])
settings = get_settings()


class HealthResponse(BaseModel):
    status: str
    postgres: str
    qdrant: str
    environment: str


class MetricsResponse(BaseModel):
    total_documents: int
    total_cases: int
    total_queries: int
    avg_retrieval_latency_ms: int
    avg_total_latency_ms: int
    total_chunks_indexed: int


async def _check_postgres() -> str:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return "connected"
    except Exception:
        return "disconnected"


def _check_qdrant() -> str:
    try:
        client = QdrantClient(url=settings.qdrant_url)
        client.get_collections()
        return "connected"
    except Exception:
        return "disconnected"


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    postgres_status = await _check_postgres()
    qdrant_status = _check_qdrant()

    overall_status = (
        "ok"
        if postgres_status == "connected" and qdrant_status == "connected"
        else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        postgres=postgres_status,
        qdrant=qdrant_status,
        environment=settings.environment,
    )


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(db: AsyncSession = Depends(get_db)) -> MetricsResponse:
    total_documents = (
        await db.execute(select(func.count()).select_from(Document))
    ).scalar_one()

    total_cases = (
        await db.execute(select(func.count()).select_from(Case))
    ).scalar_one()

    total_queries = (
        await db.execute(select(func.count()).select_from(QueryLog))
    ).scalar_one()

    avg_retrieval = (
        await db.execute(select(func.avg(QueryLog.retrieval_latency_ms)))
    ).scalar_one() or 0

    avg_total = (
        await db.execute(select(func.avg(QueryLog.total_latency_ms)))
    ).scalar_one() or 0

    total_chunks = (
        await db.execute(select(func.coalesce(func.sum(Document.chunk_count), 0)))
    ).scalar_one()

    client = QdrantClient(url=settings.qdrant_url)
    try:
        qdrant_points = client.count(
            collection_name=settings.qdrant_collection, exact=True
        ).count
        total_chunks_indexed = max(int(total_chunks), qdrant_points)
    except Exception:
        total_chunks_indexed = int(total_chunks)

    return MetricsResponse(
        total_documents=int(total_documents),
        total_cases=int(total_cases),
        total_queries=int(total_queries),
        avg_retrieval_latency_ms=int(avg_retrieval),
        avg_total_latency_ms=int(avg_total),
        total_chunks_indexed=int(total_chunks_indexed),
    )
