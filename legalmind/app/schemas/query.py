from uuid import UUID

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    case_id: UUID
    tenant_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    filename: str
    page: int
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieval_latency_ms: int
    llm_latency_ms: int
