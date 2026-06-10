from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class DocumentDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: str
    case_id: UUID
    filename: str
    original_filename: str
    file_path: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    chunk_count_in_qdrant: int = 0
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    filename: str
    status: DocumentStatus
    chunk_count: int
    message: str = "Document uploaded successfully"


class DocumentListResponse(BaseModel):
    documents: list[DocumentDetail]
    total: int
