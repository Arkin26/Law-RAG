import json
import time
from dataclasses import dataclass
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import AsyncSessionLocal, get_db
from app.models.case import Case
from app.models.query_log import QueryLog
from app.schemas.query import Citation, QueryRequest, QueryResponse
from app.services.embedder import embed_texts
from app.services.llm import stream_answer
from app.services.reranker import rerank
from app.services.vector_store import (
    FULL_RETRIEVAL_TOP_K,
    PREFLIGHT_TOP_K,
    hybrid_search,
)

router = APIRouter(prefix="/query", tags=["query"])

MIN_RERANK_CHUNK_CHARS = 40
RERANK_MIN_TOP_SCORE = -0.5


@dataclass
class RetrievalResult:
    reranked: list[dict]
    retrieval_ms: int
    llm_ms: int
    answer: str | None = None
    citations: list[Citation] | None = None
    early_exit: bool = False


async def _get_case_context(
    db: AsyncSession, case_id: UUID, tenant_id: str
) -> tuple[Case, list[str]]:
    result = await db.execute(
        select(Case)
        .options(selectinload(Case.documents))
        .where(Case.id == case_id, Case.tenant_id == tenant_id)
    )
    case = result.scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    document_names = [doc.original_filename for doc in case.documents]
    return case, document_names


def _not_relevant_answer(case_name: str) -> str:
    return (
        f"This question doesn't appear to be relevant to the documents in the "
        f"{case_name} case. Please make sure you have selected the correct case "
        "or try rephrasing your question."
    )


def _low_confidence_answer(case_name: str) -> str:
    return (
        f"I could not find relevant information in the {case_name} documents "
        "to answer this question."
    )


async def check_case_relevance(
    question: str,
    case_id: UUID,
    tenant_id: str,
    query_embedding,
) -> tuple[bool, int, float]:
    """Lightweight pre-flight search (top_k=3)."""
    start = time.perf_counter()
    result = hybrid_search(
        query_embedding=query_embedding,
        query_text=question,
        tenant_id=tenant_id,
        case_id=case_id,
        top_k=PREFLIGHT_TOP_K,
    )
    latency_ms = int((time.perf_counter() - start) * 1000)
    is_relevant = not result["low_confidence"]
    return is_relevant, latency_ms, result["max_score"]


async def _retrieve_and_rerank(
    request: QueryRequest,
    case: Case,
    query_embedding,
) -> RetrievalResult:
    pipeline_start = time.perf_counter()

    is_relevant, preflight_ms, preflight_score = await check_case_relevance(
        request.question,
        request.case_id,
        request.tenant_id,
        query_embedding,
    )
    if not is_relevant:
        logger.info(
            "query blocked preflight case_id={} score={:.4f} latency_ms={}",
            request.case_id,
            preflight_score,
            preflight_ms,
        )
        return RetrievalResult(
            reranked=[],
            retrieval_ms=preflight_ms,
            llm_ms=0,
            answer=_not_relevant_answer(case.name),
            citations=[],
            early_exit=True,
        )

    retrieval_start = time.perf_counter()
    retrieval_result = hybrid_search(
        query_embedding=query_embedding,
        query_text=request.question,
        tenant_id=request.tenant_id,
        case_id=request.case_id,
        top_k=FULL_RETRIEVAL_TOP_K,
    )
    candidates = retrieval_result["chunks"]
    unique_doc_ids = {str(c.get("document_id", "")) for c in candidates}
    logger.info(
        "retrieval case_id={} candidates={} unique_documents={} max_score={:.4f}",
        request.case_id,
        len(candidates),
        len(unique_doc_ids),
        retrieval_result["max_score"],
    )

    if retrieval_result["low_confidence"]:
        retrieval_ms = int((time.perf_counter() - pipeline_start) * 1000)
        logger.info(
            "query blocked low_confidence case_id={} score={:.4f}",
            request.case_id,
            retrieval_result["max_score"],
        )
        return RetrievalResult(
            reranked=[],
            retrieval_ms=retrieval_ms,
            llm_ms=0,
            answer=_low_confidence_answer(case.name),
            citations=[],
            early_exit=True,
        )

    rerank_candidates = [
        c
        for c in candidates
        if len(str(c.get("text", "")).strip()) >= MIN_RERANK_CHUNK_CHARS
    ]
    if not rerank_candidates:
        retrieval_ms = int((time.perf_counter() - pipeline_start) * 1000)
        logger.info(
            "query blocked no_substantive_chunks case_id={}",
            request.case_id,
        )
        return RetrievalResult(
            reranked=[],
            retrieval_ms=retrieval_ms,
            llm_ms=0,
            answer=_low_confidence_answer(case.name),
            citations=[],
            early_exit=True,
        )

    reranked = await rerank(request.question, rerank_candidates, top_k=request.top_k)
    retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)

    if not reranked or float(reranked[0].get("score", 0)) < RERANK_MIN_TOP_SCORE:
        logger.info(
            "query blocked low_rerank_score case_id={} top_score={:.4f}",
            request.case_id,
            float(reranked[0].get("score", 0)) if reranked else 0.0,
        )
        return RetrievalResult(
            reranked=[],
            retrieval_ms=retrieval_ms,
            llm_ms=0,
            answer=_low_confidence_answer(case.name),
            citations=[],
            early_exit=True,
        )

    return RetrievalResult(
        reranked=reranked,
        retrieval_ms=retrieval_ms,
        llm_ms=0,
    )


async def _persist_query_log(
    db: AsyncSession,
    request: QueryRequest,
    answer: str,
    citations: list[Citation],
    reranked: list[dict],
    retrieval_ms: int,
    llm_ms: int,
) -> None:
    total_ms = retrieval_ms + llm_ms
    source_documents = [
        {
            "doc_id": chunk.get("document_id", ""),
            "filename": chunk.get("filename", ""),
            "page": chunk.get("page", 0),
            "chunk_text": str(chunk.get("text", ""))[:500],
        }
        for chunk in reranked
    ]

    query_log = QueryLog(
        tenant_id=request.tenant_id,
        question=request.question,
        answer=answer,
        source_documents=source_documents,
        retrieval_latency_ms=retrieval_ms,
        llm_latency_ms=llm_ms,
        total_latency_ms=total_ms,
    )
    db.add(query_log)
    await db.commit()


@router.post("", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> QueryResponse:
    case, document_names = await _get_case_context(db, request.case_id, request.tenant_id)
    query_embedding = (await embed_texts([request.question]))[0]
    retrieval = await _retrieve_and_rerank(request, case, query_embedding)

    if retrieval.early_exit:
        await _persist_query_log(
            db,
            request,
            retrieval.answer or "",
            retrieval.citations or [],
            [],
            retrieval.retrieval_ms,
            0,
        )
        return QueryResponse(
            answer=retrieval.answer or "",
            citations=retrieval.citations or [],
            retrieval_latency_ms=retrieval.retrieval_ms,
            llm_latency_ms=0,
        )

    llm_start = time.perf_counter()
    answer_tokens: list[str] = []
    citations: list[Citation] = []

    async for token in stream_answer(
        request.question,
        retrieval.reranked,
        case_name=case.name,
        document_count=case.document_count,
        document_names=document_names,
    ):
        if token.startswith("{") and "citations" in token:
            payload = json.loads(token)
            citations = [Citation(**item) for item in payload.get("citations", [])]
        else:
            answer_tokens.append(token)

    answer = "".join(answer_tokens).strip()
    llm_ms = max(1, int((time.perf_counter() - llm_start) * 1000))

    await _persist_query_log(
        db, request, answer, citations, retrieval.reranked, retrieval.retrieval_ms, llm_ms
    )

    logger.info(
        "query completed case_id={} question={} retrieval_ms={} llm_ms={}",
        request.case_id,
        request.question[:100],
        retrieval.retrieval_ms,
        llm_ms,
    )

    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieval_latency_ms=retrieval.retrieval_ms,
        llm_latency_ms=llm_ms,
    )


@router.post("/stream")
async def query_documents_stream(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    case, document_names = await _get_case_context(db, request.case_id, request.tenant_id)

    async def event_generator():
        query_embedding = (await embed_texts([request.question]))[0]
        retrieval = await _retrieve_and_rerank(request, case, query_embedding)

        if retrieval.early_exit:
            answer = retrieval.answer or ""
            yield (
                f"data: {json.dumps({'token': answer, 'done': True, 'citations': []})}\n\n"
            )
            async with AsyncSessionLocal() as session:
                await _persist_query_log(
                    session,
                    request,
                    answer,
                    [],
                    [],
                    retrieval.retrieval_ms,
                    0,
                )
            return

        llm_start = time.perf_counter()
        answer_tokens: list[str] = []
        citations: list[Citation] = []

        async for token in stream_answer(
            request.question,
            retrieval.reranked,
            case_name=case.name,
            document_count=case.document_count,
            document_names=document_names,
        ):
            if token.startswith("{") and "citations" in token:
                payload = json.loads(token)
                citations = [Citation(**item) for item in payload.get("citations", [])]
                yield (
                    f"data: {json.dumps({'citations': [c.model_dump() for c in citations], 'done': True})}\n\n"
                )
            else:
                answer_tokens.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"

        llm_ms = max(1, int((time.perf_counter() - llm_start) * 1000))
        answer = "".join(answer_tokens).strip()

        async with AsyncSessionLocal() as session:
            await _persist_query_log(
                session,
                request,
                answer,
                citations,
                retrieval.reranked,
                retrieval.retrieval_ms,
                llm_ms,
            )

    return StreamingResponse(event_generator(), media_type="text/event-stream")
