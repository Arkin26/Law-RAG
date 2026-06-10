from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.document import DocumentDetail


class CaseCreate(BaseModel):
    name: str = Field(min_length=1)
    description: str | None = None
    case_type: str = Field(min_length=1)
    tenant_id: str = "default"


class CaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    case_type: str
    status: str
    document_count: int
    created_at: datetime


class CaseDetail(CaseResponse):
    documents: list[DocumentDetail]


class CaseListResponse(BaseModel):
    cases: list[CaseResponse]
    total: int
