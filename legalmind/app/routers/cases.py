import os
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_db
from app.models.case import Case
from app.models.document import Document
from app.schemas.case import CaseCreate, CaseDetail, CaseListResponse, CaseResponse
from app.schemas.document import DocumentDetail
from app.services.vector_store import delete_case_vectors

router = APIRouter(prefix="/cases", tags=["cases"])


@router.post("", response_model=CaseResponse, status_code=201)
async def create_case(
    payload: CaseCreate,
    db: AsyncSession = Depends(get_db),
) -> CaseResponse:
    case = Case(
        tenant_id=payload.tenant_id,
        name=payload.name,
        description=payload.description,
        case_type=payload.case_type,
    )
    db.add(case)
    await db.commit()
    await db.refresh(case)
    return CaseResponse(
        id=case.id,
        name=case.name,
        description=case.description,
        case_type=case.case_type,
        status=case.status.value,
        document_count=case.document_count,
        created_at=case.created_at,
    )


@router.get("", response_model=CaseListResponse)
async def list_cases(
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> CaseListResponse:
    result = await db.execute(
        select(Case)
        .where(Case.tenant_id == tenant_id)
        .order_by(Case.created_at.desc())
    )
    cases = result.scalars().all()
    total = (
        await db.execute(
            select(func.count()).select_from(Case).where(Case.tenant_id == tenant_id)
        )
    ).scalar_one()

    return CaseListResponse(
        cases=[
            CaseResponse(
                id=case.id,
                name=case.name,
                description=case.description,
                case_type=case.case_type,
                status=case.status.value,
                document_count=case.document_count,
                created_at=case.created_at,
            )
            for case in cases
        ],
        total=total,
    )


@router.get("/{case_id}", response_model=CaseDetail)
async def get_case(
    case_id: UUID,
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> CaseDetail:
    result = await db.execute(
        select(Case)
        .options(selectinload(Case.documents))
        .where(Case.id == case_id, Case.tenant_id == tenant_id)
    )
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    documents = sorted(case.documents, key=lambda doc: doc.created_at)
    return CaseDetail(
        id=case.id,
        name=case.name,
        description=case.description,
        case_type=case.case_type,
        status=case.status.value,
        document_count=case.document_count,
        created_at=case.created_at,
        documents=[DocumentDetail.model_validate(doc) for doc in documents],
    )


@router.delete("/{case_id}")
async def delete_case(
    case_id: UUID,
    tenant_id: str = "default",
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    result = await db.execute(
        select(Case)
        .options(selectinload(Case.documents))
        .where(Case.id == case_id, Case.tenant_id == tenant_id)
    )
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    delete_case_vectors(case_id)

    for document in case.documents:
        file_path = Path(document.file_path)
        if file_path.exists():
            os.remove(file_path)

    await db.delete(case)
    await db.commit()
    logger.info("Deleted case {} and {} documents", case_id, len(case.documents))
    return {"message": "Case deleted successfully"}
