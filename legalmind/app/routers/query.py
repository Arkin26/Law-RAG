import json
import time

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import AsyncSessionLocal, get_db
from app.models.query_log import QueryLog
from app.schemas.query import Citation, QueryRequest, QueryResponse
from app.services.embedder import embed_texts
from app.services.llm import stream_answer
from app.services.reranker import rerank
from app.services.vector_store import hybrid_search

router = APIRouter(prefix="/query", tags=["query"])


async def _retrieve_and_rerank(request: QueryRequest) -> tuple[list[dict], int]:
    start = time.perf_counter()
    query_embedding = (await embed_texts([request.question]))[0]
    candidates = hybrid_search(
        query_embedding=query_embedding,
        query_text=request.question,
        tenant_id=request.tenant_id,
        top_k=20,
    )
    reranked = await rerank(request.question, candidates, top_k=request.top_k)
    retrieval_ms = int((time.perf_counter() - start) * 1000)
    return reranked, retrieval_ms


@router.post("", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> QueryResponse:
    reranked, retrieval_ms = await _retrieve_and_rerank(request)

    llm_start = time.perf_counter()
    answer_tokens: list[str] = []
    citations: list[Citation] = []

    async for token in stream_answer(request.question, reranked):
        if token.startswith("{") and "citations" in token:
            payload = json.loads(token)
            citations = [Citation(**item) for item in payload.get("citations", [])]
        else:
            answer_tokens.append(token)

    answer = "".join(answer_tokens).strip()
    llm_ms = max(1, int((time.perf_counter() - llm_start) * 1000))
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

    logger.info(
        "query completed question={} retrieval_ms={} llm_ms={}",
        request.question[:100],
        retrieval_ms,
        llm_ms,
    )

    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieval_latency_ms=retrieval_ms,
        llm_latency_ms=llm_ms,
    )


@router.post("/stream")
async def query_documents_stream(request: QueryRequest) -> StreamingResponse:
    reranked, retrieval_ms = await _retrieve_and_rerank(request)

    async def event_generator():
        llm_start = time.perf_counter()
        answer_tokens: list[str] = []

        async for token in stream_answer(request.question, reranked):
            if token.startswith("{") and "citations" in token:
                payload = json.loads(token)
                citations = payload.get("citations", [])
                yield f"data: {json.dumps({'citations': citations, 'done': True})}\n\n"
            else:
                answer_tokens.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"

        llm_ms = max(1, int((time.perf_counter() - llm_start) * 1000))
        total_ms = retrieval_ms + llm_ms
        answer = "".join(answer_tokens).strip()

        source_documents = [
            {
                "doc_id": chunk.get("document_id", ""),
                "filename": chunk.get("filename", ""),
                "page": chunk.get("page", 0),
                "chunk_text": str(chunk.get("text", ""))[:500],
            }
            for chunk in reranked
        ]

        async with AsyncSessionLocal() as session:
            query_log = QueryLog(
                tenant_id=request.tenant_id,
                question=request.question,
                answer=answer,
                source_documents=source_documents,
                retrieval_latency_ms=retrieval_ms,
                llm_latency_ms=llm_ms,
                total_latency_ms=total_ms,
            )
            session.add(query_log)
            await session.commit()

    return StreamingResponse(event_generator(), media_type="text/event-stream")
