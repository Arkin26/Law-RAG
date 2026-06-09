import json
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.main import app, lifespan
from app.models.query_log import QueryLog
from app.services.reranker import init_reranker, rerank

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF_DIR = PROJECT_ROOT / "storage" / "pdfs" / "sample_docs"


@pytest.fixture
async def http_client():
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test", timeout=120.0) as ac:
            yield ac


@pytest.fixture
async def ensure_document_uploaded(http_client: AsyncClient):
    list_response = await http_client.get("/documents")
    if list_response.json()["total"] > 0:
        return

    sample_pdf = sorted(SAMPLE_PDF_DIR.glob("*.pdf"), key=lambda p: p.stat().st_size)[0]
    with sample_pdf.open("rb") as pdf_file:
        response = await http_client.post(
            "/documents/upload",
            files={"file": (sample_pdf.name, pdf_file, "application/pdf")},
        )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_1_reranker_output_is_correct():
    """Reranker returns top 5 results sorted by score descending."""
    init_reranker()
    query = "termination notice period"
    candidates = [
        {"text": f"Clause {i}: termination requires {30 - i} days notice."}
        for i in range(10)
    ]
    results = await rerank(query, candidates, top_k=5)

    assert len(results) == 5
    scores = [result["score"] for result in results]
    assert all(isinstance(score, float) for score in scores)
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_2_query_returns_valid_response(http_client: AsyncClient, ensure_document_uploaded):
    """POST /query returns answer with citations."""
    response = await http_client.post(
        "/query",
        json={"question": "What are the termination clauses?"},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["answer"]
    assert len(data["citations"]) > 0
    for citation in data["citations"]:
        assert "filename" in citation
        assert isinstance(citation["page"], int)
        assert "excerpt" in citation
    assert data["retrieval_latency_ms"] > 0


@pytest.mark.asyncio
async def test_3_query_stream_streams_tokens(http_client: AsyncClient, ensure_document_uploaded):
    """POST /query/stream returns SSE tokens and final citations."""
    async with http_client.stream(
        "POST",
        "/query/stream",
        json={"question": "What confidentiality obligations apply?"},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        token_events = 0
        final_event = None
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line.removeprefix("data: "))
            if "token" in payload:
                token_events += 1
            if payload.get("done") is True:
                final_event = payload

        assert token_events > 0
        assert final_event is not None
        assert "citations" in final_event


@pytest.mark.asyncio
async def test_4_query_log_is_persisted(http_client: AsyncClient, ensure_document_uploaded):
    """Query log record is saved after POST /query."""
    question = f"What governing law applies to this agreement? ({uuid.uuid4()})"
    await http_client.post("/query", json={"question": question})

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(QueryLog)
            .where(QueryLog.question == question)
            .order_by(QueryLog.created_at.desc())
        )
        log = result.scalars().first()
        assert log is not None
        assert log.answer
        assert log.source_documents
        assert log.retrieval_latency_ms > 0
        assert log.llm_latency_ms > 0
        assert log.total_latency_ms > 0


@pytest.mark.asyncio
async def test_5_metrics_returns_correct_schema(http_client: AsyncClient, ensure_document_uploaded):
    """GET /metrics returns all required non-negative fields."""
    response = await http_client.get("/metrics")
    assert response.status_code == 200
    data = response.json()

    required_fields = [
        "total_documents",
        "total_queries",
        "avg_retrieval_latency_ms",
        "avg_total_latency_ms",
        "total_chunks_indexed",
    ]
    for field in required_fields:
        assert field in data
        assert isinstance(data[field], int)
        assert data[field] >= 0

    assert data["total_documents"] >= 1


@pytest.mark.asyncio
async def test_6_query_unrelated_returns_graceful_response(http_client: AsyncClient):
    """Unrelated query returns graceful not-found style answer."""
    response = await http_client.post(
        "/query",
        json={"question": "What is the capital of Mongolia?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "could not find this information" in data["answer"].lower()
    assert data["citations"] == []
