import os
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models.case import Case
from app.models.document import Document, DocumentStatus
from app.schemas.document import (
    DocumentDetail,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.services.chunker import chunk_pages
from app.services.embedder import embed_texts
from app.services.pdf_parser import parse_pdf
from app.services.vector_store import (
    count_chunks_for_document,
    delete_document_vectors,
    upsert_chunks,
)

router = APIRouter(prefix="/documents", tags=["documents"])
settings = get_settings()


def _ensure_storage_dir() -> Path:
    storage_dir = Path(settings.storage_path)
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    case_id: UUID = Form(...),
    tenant_id: str = Form("default"),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    case_result = await db.execute(
        select(Case).where(Case.id == case_id, Case.tenant_id == tenant_id)
    )
    case = case_result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")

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
        case_id=case_id,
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
        upsert_chunks(chunks, embeddings, document_id, tenant_id, case_id)

        document.status = DocumentStatus.READY
        document.page_count = len(pages)
        document.chunk_count = len(chunks)
        case.document_count += 1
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
    case_id: UUID | None = None,
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    query = select(Document).where(Document.tenant_id == tenant_id)
    count_query = select(func.count()).select_from(Document).where(
        Document.tenant_id == tenant_id
    )
    if case_id is not None:
        query = query.where(Document.case_id == case_id)
        count_query = count_query.where(Document.case_id == case_id)

    result = await db.execute(query.order_by(Document.created_at.desc()))
    documents = result.scalars().all()
    total = (await db.execute(count_query)).scalar_one()
    document_details = []
    for doc in documents:
        detail = DocumentDetail.model_validate(doc)
        detail.chunk_count_in_qdrant = await count_chunks_for_document(doc.id)
        document_details.append(detail)

    return DocumentListResponse(documents=document_details, total=total)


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

    detail = DocumentDetail.model_validate(document)
    detail.chunk_count_in_qdrant = await count_chunks_for_document(document.id)
    return detail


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

    case_result = await db.execute(select(Case).where(Case.id == document.case_id))
    case = case_result.scalar_one_or_none()

    delete_document_vectors(document_id)

    file_path = Path(document.file_path)
    if file_path.exists():
        os.remove(file_path)

    await db.delete(document)
    if case is not None and case.document_count > 0:
        case.document_count -= 1
    await db.commit()
    return {"message": "Document deleted successfully"}
