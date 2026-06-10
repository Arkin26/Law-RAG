"""Ingest HTML documents from docs/ through the LegalMind pipeline."""

import asyncio
import shutil
import uuid
from pathlib import Path

from app.config import get_settings
from app.database import AsyncSessionLocal
from app.models.case import Case
from app.models.document import Document, DocumentStatus
from app.services.chunker import chunk_pages
from app.services.embedder import embed_texts, init_embedder
from app.services.html_parser import parse_html
from app.services.vector_store import ensure_hybrid_collection, upsert_chunks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"


async def ingest_html_file(
    html_path: Path, case_id: uuid.UUID, tenant_id: str = "default"
) -> dict:
    settings = get_settings()
    storage_dir = Path(settings.storage_path)
    storage_dir.mkdir(parents=True, exist_ok=True)

    document_id = uuid.uuid4()
    stored_filename = f"{document_id}_{html_path.name}"
    stored_path = storage_dir / stored_filename
    shutil.copy2(html_path, stored_path)

    pages = parse_html(html_path)
    if not pages:
        raise ValueError(f"No extractable text in {html_path.name}")

    chunks = chunk_pages(pages)
    texts = [str(chunk["text"]) for chunk in chunks]
    embeddings = await embed_texts(texts)
    upsert_chunks(chunks, embeddings, document_id, tenant_id, case_id)

    async with AsyncSessionLocal() as session:
        document = Document(
            id=document_id,
            tenant_id=tenant_id,
            case_id=case_id,
            filename=stored_filename,
            original_filename=html_path.name,
            file_path=str(stored_path),
            file_size_bytes=html_path.stat().st_size,
            page_count=len(pages),
            chunk_count=len(chunks),
            status=DocumentStatus.READY,
        )
        session.add(document)
        await session.commit()

    return {
        "document_id": str(document_id),
        "filename": html_path.name,
        "pages": len(pages),
        "chunks": len(chunks),
    }


async def main() -> None:
    html_files = sorted(DOCS_DIR.glob("*.html"))
    if not html_files:
        raise SystemExit(f"No HTML files found in {DOCS_DIR}")

    init_embedder()
    ensure_hybrid_collection()

    async with AsyncSessionLocal() as session:
        case = Case(
            tenant_id="default",
            name="HTML Import Case",
            case_type="General",
        )
        session.add(case)
        await session.commit()
        await session.refresh(case)
        case_id = case.id

    results = []
    for html_path in html_files:
        print(f"Ingesting {html_path.name}...")
        result = await ingest_html_file(html_path, case_id=case_id)
        results.append(result)
        print(
            f"  -> document_id={result['document_id']} "
            f"pages={result['pages']} chunks={result['chunks']}"
        )

    print(f"\nDone. Ingested {len(results)} documents.")


if __name__ == "__main__":
    asyncio.run(main())
