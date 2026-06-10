import uuid
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient

from app.config import get_settings
from app.main import app, lifespan
from tests.conftest import create_test_case
from app.services.chunker import chunk_pages
from app.services.embedder import embed_texts, get_embedder, init_embedder
from app.services.pdf_parser import parse_pdf
from app.services.vector_store import (
    count_document_points,
    ensure_hybrid_collection,
    get_qdrant_client,
    upsert_chunks,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF_DIR = PROJECT_ROOT / "storage" / "pdfs" / "sample_docs"


def _get_sample_pdf() -> Path:
    pdfs = sorted(SAMPLE_PDF_DIR.glob("*.pdf"), key=lambda p: p.stat().st_size)
    if not pdfs:
        raise FileNotFoundError("No sample PDFs found in storage/pdfs/sample_docs/")
    return pdfs[0]


@pytest.fixture
async def http_client():
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


def test_1_pdf_parser_extracts_text_with_page_numbers():
    """PDF parser returns text with integer page numbers starting at 1."""
    sample_pdf = _get_sample_pdf()
    pages = parse_pdf(sample_pdf)

    assert isinstance(pages, list)
    assert len(pages) > 0
    for page in pages:
        assert "text" in page
        assert "page" in page
        assert "filename" in page
        assert isinstance(page["page"], int)
        assert page["page"] >= 1
        assert str(page["text"]).strip()


def test_2_chunker_produces_correct_output():
    """Chunker preserves metadata and creates overlapping chunks."""
    sample_pdf = _get_sample_pdf()
    pages = parse_pdf(sample_pdf)
    chunks = chunk_pages(pages)

    assert len(chunks) > 0
    for chunk in chunks:
        assert len(str(chunk["text"])) <= 600
        assert "page" in chunk
        assert "filename" in chunk
        assert "chunk_index" in chunk

    if len(chunks) > 1:
        assert str(chunks[0]["text"]) != str(chunks[1]["text"])


@pytest.mark.asyncio
async def test_3_embedder_produces_correct_shape():
    """Embedder returns normalized 384-d vectors and loads once."""
    init_embedder()
    model_first = get_embedder()

    texts = [f"legal clause text number {i}" for i in range(5)]
    embeddings = await embed_texts(texts)

    assert embeddings.shape == (5, 384)
    assert embeddings.dtype in (np.float32, np.float64)
    assert np.all(embeddings >= -1.0)
    assert np.all(embeddings <= 1.0)
    assert get_embedder() is model_first


@pytest.mark.asyncio
async def test_4_vector_store_upsert_and_count():
    """Upserting chunks increases Qdrant count with correct metadata."""
    ensure_hybrid_collection()
    settings = get_settings()
    client = get_qdrant_client()
    before = client.count(collection_name=settings.qdrant_collection, exact=True).count

    document_id = uuid.uuid4()
    chunks = [
        {
            "text": f"Test legal clause {i} about termination and notice periods.",
            "page": 1,
            "chunk_index": i,
            "filename": "test.pdf",
        }
        for i in range(10)
    ]
    embeddings = np.random.rand(10, 384).astype(np.float32)
    case_id = uuid.uuid4()
    upsert_chunks(chunks, embeddings, document_id, "default", case_id)

    after = client.count(collection_name=settings.qdrant_collection, exact=True).count
    assert after == before + 10

    doc_count = count_document_points(document_id)
    assert doc_count == 10

    points = client.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter={
            "must": [
                {"key": "document_id", "match": {"value": str(document_id)}},
            ]
        },
        limit=1,
        with_payload=True,
    )[0]
    assert points[0].payload["filename"] == "test.pdf"
    assert points[0].payload["page"] == 1


@pytest.mark.asyncio
async def test_5_upload_document_end_to_end(http_client: AsyncClient):
    """POST /documents/upload ingests PDF through full pipeline."""
    case_id = await create_test_case(http_client)
    sample_pdf = _get_sample_pdf()
    with sample_pdf.open("rb") as pdf_file:
        response = await http_client.post(
            "/documents/upload",
            data={"case_id": case_id},
            files={"file": (sample_pdf.name, pdf_file, "application/pdf")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["chunk_count"] > 0
    document_id = data["document_id"]

    list_response = await http_client.get("/documents")
    assert list_response.status_code == 200
    documents = list_response.json()["documents"]
    uploaded = next(doc for doc in documents if doc["id"] == document_id)
    assert uploaded["status"] == "ready"

    assert count_document_points(uuid.UUID(document_id)) > 0

    settings = get_settings()
    file_path = Path(settings.storage_path) / uploaded["filename"]
    assert file_path.exists()


@pytest.mark.asyncio
async def test_6_upload_non_pdf_returns_400(http_client: AsyncClient):
    """Uploading a non-PDF file returns 400."""
    case_id = await create_test_case(http_client)
    response = await http_client.post(
        "/documents/upload",
        data={"case_id": case_id},
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are supported"
