import asyncio
import hashlib
import re
from collections import Counter
from uuid import UUID, uuid4

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    NamedSparseVector,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import get_settings

settings = get_settings()
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
RELEVANCE_THRESHOLD = 0.35
FULL_RETRIEVAL_TOP_K = 40
PREFLIGHT_TOP_K = 3


def get_qdrant_client() -> QdrantClient:
    kwargs: dict[str, str] = {"url": settings.qdrant_url}
    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key
    return QdrantClient(**kwargs)


def ensure_hybrid_collection() -> None:
    client = get_qdrant_client()
    collections = {collection.name for collection in client.get_collections().collections}

    if settings.qdrant_collection not in collections:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=384, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False))
            },
        )
        return

    info = client.get_collection(settings.qdrant_collection)
    has_dense = DENSE_VECTOR_NAME in (info.config.params.vectors or {})
    has_sparse = SPARSE_VECTOR_NAME in (info.config.params.sparse_vectors or {})

    if not has_dense or not has_sparse:
        client.delete_collection(settings.qdrant_collection)
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=384, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False))
            },
        )


def ensure_payload_indexes() -> None:
    client = get_qdrant_client()
    for field_name in ("tenant_id", "case_id", "document_id"):
        try:
            client.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def text_to_sparse_vector(text: str) -> SparseVector:
    tokens = _tokenize(text)
    counts = Counter(tokens)
    indices: list[int] = []
    values: list[float] = []

    for token, count in counts.items():
        token_hash = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % (2**31)
        indices.append(token_hash)
        values.append(float(count))

    return SparseVector(indices=indices, values=values)


def upsert_chunks(
    chunks: list[dict],
    embeddings: np.ndarray,
    document_id: UUID,
    tenant_id: str,
    case_id: UUID,
) -> None:
    client = get_qdrant_client()
    points: list[PointStruct] = []

    for index, chunk in enumerate(chunks):
        point_id = str(uuid4())
        points.append(
            PointStruct(
                id=point_id,
                vector={
                    DENSE_VECTOR_NAME: embeddings[index].tolist(),
                    SPARSE_VECTOR_NAME: text_to_sparse_vector(str(chunk["text"])),
                },
                payload={
                    "document_id": str(document_id),
                    "case_id": str(case_id),
                    "tenant_id": tenant_id,
                    "filename": chunk["filename"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                },
            )
        )

    client.upsert(collection_name=settings.qdrant_collection, points=points)


def delete_document_vectors(document_id: UUID) -> None:
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=str(document_id)),
                )
            ]
        ),
    )


def delete_case_vectors(case_id: UUID) -> None:
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="case_id",
                    match=MatchValue(value=str(case_id)),
                )
            ]
        ),
    )


def count_document_points(document_id: UUID) -> int:
    client = get_qdrant_client()
    result = client.count(
        collection_name=settings.qdrant_collection,
        count_filter=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=str(document_id)),
                )
            ]
        ),
        exact=True,
    )
    return result.count


async def count_chunks_for_document(document_id: str | UUID) -> int:
    """Count how many Qdrant points exist for a given document_id."""
    loop = asyncio.get_event_loop()
    doc_uuid = UUID(str(document_id))
    return await loop.run_in_executor(None, count_document_points, doc_uuid)


def _reciprocal_rank_fusion(
    result_lists: list[list],
    top_k: int,
    k: int = 60,
) -> tuple[list[dict], float]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}
    dense_scores: dict[str, float] = {}

    if result_lists:
        for point in result_lists[0]:
            dense_scores[str(point.id)] = float(point.score)

    for results in result_lists:
        for rank, point in enumerate(results):
            point_id = str(point.id)
            scores[point_id] = scores.get(point_id, 0.0) + 1.0 / (k + rank + 1)
            payloads[point_id] = point.payload or {}

    ranked_ids = sorted(scores.keys(), key=lambda point_id: scores[point_id], reverse=True)
    chunks = [
        {
            "text": payloads[point_id].get("text", ""),
            "filename": payloads[point_id].get("filename", ""),
            "page": payloads[point_id].get("page", 0),
            "chunk_index": payloads[point_id].get("chunk_index", 0),
            "document_id": payloads[point_id].get("document_id", ""),
            "case_id": payloads[point_id].get("case_id", ""),
            "score": scores[point_id],
            "dense_score": dense_scores.get(point_id, 0.0),
        }
        for point_id in ranked_ids[:top_k]
    ]

    max_dense_score = max(dense_scores.values(), default=0.0)
    return chunks, max_dense_score


def hybrid_search(
    query_embedding: np.ndarray,
    query_text: str,
    tenant_id: str,
    case_id: UUID,
    top_k: int = FULL_RETRIEVAL_TOP_K,
) -> dict:
    client = get_qdrant_client()
    search_filter = Filter(
        must=[
            FieldCondition(
                key="tenant_id",
                match=MatchValue(value=tenant_id),
            ),
            FieldCondition(
                key="case_id",
                match=MatchValue(value=str(case_id)),
            ),
        ]
    )

    dense_results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=(DENSE_VECTOR_NAME, query_embedding.tolist()),
        query_filter=search_filter,
        limit=top_k,
        with_payload=True,
    )
    sparse_results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=NamedSparseVector(
            name=SPARSE_VECTOR_NAME,
            vector=text_to_sparse_vector(query_text),
        ),
        query_filter=search_filter,
        limit=top_k,
        with_payload=True,
    )

    chunks, max_dense_score = _reciprocal_rank_fusion(
        [dense_results, sparse_results], top_k=top_k
    )
    low_confidence = not chunks or max_dense_score < RELEVANCE_THRESHOLD

    return {
        "chunks": chunks,
        "low_confidence": low_confidence,
        "max_score": max_dense_score,
    }
