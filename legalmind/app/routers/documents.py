import os
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.document import Document, DocumentStatus
from app.schemas.document import (
    DocumentDetail,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.services.chunker import chunk_pages
from app.services.embedder import embed_texts
from app.services.pdf_parser import parse_pdf
from app.services.vector_store import delete_document_vectors, upsert_chunks

router = APIRouter(prefix="/documents", tags=["documents"])
settings = get_settings()


def _ensure_storage_dir() -> Path:
    storage_dir = Path(settings.storage_path)
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    document_id = uuid.uuid4()
    storage_dir = _ensure_storage_dir()
    stored_filename = f"{document_id}_{file.filename}"
    file_path = storage_dir / stored_filename
    file_path.write_bytes(content)

    document = Document(
        id=document_id,
        tenant_id=tenant_id,
        filename=stored_filename,
        original_filename=file.filename,
        file_path=str(file_path),
        file_size_bytes=len(content),
        status=DocumentStatus.PROCESSING,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    try:
        pages = parse_pdf(file_path)
        if not pages:
            raise ValueError("No extractable text found in PDF")

        chunks = chunk_pages(pages)
        texts = [str(chunk["text"]) for chunk in chunks]
        embeddings = await embed_texts(texts)
        upsert_chunks(chunks, embeddings, document_id, tenant_id)

        document.status = DocumentStatus.READY
        document.page_count = len(pages)
        document.chunk_count = len(chunks)
        await db.commit()
        await db.refresh(document)
    except Exception as exc:
        logger.exception("Document ingestion failed for {}", document_id)
        document.status = DocumentStatus.FAILED
        await db.commit()
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {exc}",
        ) from exc

    return DocumentUploadResponse(
        document_id=document.id,
        filename=document.original_filename,
        status=document.status,
        chunk_count=document.chunk_count,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    result = await db.execute(
        select(Document)
        .where(Document.tenant_id == tenant_id)
        .order_by(Document.created_at.desc())
    )
    documents = result.scalars().all()
    total_result = await db.execute(
        select(func.count())
        .select_from(Document)
        .where(Document.tenant_id == tenant_id)
    )
    total = total_result.scalar_one()
    return DocumentListResponse(
        documents=[DocumentDetail.model_validate(doc) for doc in documents],
        total=total,
    )


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_document(
    document_id: UUID,
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> DocumentDetail:
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.tenant_id == tenant_id,
        )
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentDetail.model_validate(document)


@router.delete("/{document_id}")
async def delete_document(
    document_id: UUID,
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.tenant_id == tenant_id,
        )
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    delete_document_vectors(document_id)

    file_path = Path(document.file_path)
    if file_path.exists():
        os.remove(file_path)

    await db.delete(document)
    await db.commit()
    return {"message": "Document deleted successfully"}
