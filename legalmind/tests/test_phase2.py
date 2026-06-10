import subprocess
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import inspect, text

from app.database import AsyncSessionLocal, engine
from app.main import app, lifespan
from app.models.case import Case
from app.models.document import Document, DocumentStatus
from app.models.query_log import QueryLog

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
async def http_client():
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.mark.asyncio
async def test_1_alembic_migration_applies_cleanly():
    """Alembic upgrade head runs and both tables exist."""
    result = subprocess.run(
        ["alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    async with engine.connect() as conn:

        def _check_tables(sync_conn):
            inspector = inspect(sync_conn)
            tables = set(inspector.get_table_names())
            assert "documents" in tables
            assert "cases" in tables
            assert "query_logs" in tables

        await conn.run_sync(_check_tables)


@pytest.mark.asyncio
async def test_2_list_documents_returns_empty_list(http_client: AsyncClient):
    """GET /documents returns empty list with correct schema."""
    response = await http_client.get("/documents", params={"tenant_id": "test-empty-tenant"})
    assert response.status_code == 200
    data = response.json()
    assert data["documents"] == []
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_3_document_model_fields_persist():
    """Document model fields persist and retrieve correctly."""
    doc_id = uuid.uuid4()
    case_id = uuid.uuid4()
    async with AsyncSessionLocal() as session:
        case = Case(
            id=case_id,
            tenant_id="default",
            name="Test Persistence Case",
            case_type="NDA",
        )
        session.add(case)
        await session.flush()

        document = Document(
            id=doc_id,
            tenant_id="default",
            case_id=case_id,
            filename="test_uuid_contract.pdf",
            original_filename="contract.pdf",
            file_path="./storage/pdfs/test_uuid_contract.pdf",
            file_size_bytes=1024,
            page_count=5,
            chunk_count=12,
            status=DocumentStatus.READY,
        )
        session.add(document)
        await session.commit()

        result = await session.get(Document, doc_id)
        assert result is not None
        assert result.tenant_id == "default"
        assert result.filename == "test_uuid_contract.pdf"
        assert result.original_filename == "contract.pdf"
        assert result.file_path == "./storage/pdfs/test_uuid_contract.pdf"
        assert result.file_size_bytes == 1024
        assert result.page_count == 5
        assert result.chunk_count == 12
        assert result.status == DocumentStatus.READY
        assert result.created_at is not None
        assert result.updated_at is not None

        await session.delete(result)
        await session.delete(case)
        await session.commit()


@pytest.mark.asyncio
async def test_4_query_log_model_fields_persist():
    """QueryLog JSON field stores and retrieves correctly."""
    log_id = uuid.uuid4()
    sources = [
        {
            "doc_id": str(uuid.uuid4()),
            "filename": "nda.pdf",
            "page": 2,
            "chunk_text": "Confidentiality obligations apply for 3 years.",
        }
    ]
    async with AsyncSessionLocal() as session:
        query_log = QueryLog(
            id=log_id,
            tenant_id="default",
            question="What is the confidentiality period?",
            answer="Three years per Section 4.",
            source_documents=sources,
            retrieval_latency_ms=120,
            llm_latency_ms=450,
            total_latency_ms=570,
        )
        session.add(query_log)
        await session.commit()

        result = await session.get(QueryLog, log_id)
        assert result is not None
        assert result.question == "What is the confidentiality period?"
        assert result.answer == "Three years per Section 4."
        assert result.source_documents == sources
        assert result.retrieval_latency_ms == 120
        assert result.llm_latency_ms == 450
        assert result.total_latency_ms == 570
        assert result.created_at is not None

        await session.delete(result)
        await session.commit()


@pytest.mark.asyncio
async def test_5_delete_nonexistent_document_returns_404(http_client: AsyncClient):
    """DELETE /documents/{id} with non-existent ID returns 404."""
    missing_id = uuid.uuid4()
    response = await http_client.delete(f"/documents/{missing_id}")
    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"
