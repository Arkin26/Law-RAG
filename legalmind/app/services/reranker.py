import asyncio
from functools import partial

from sentence_transformers import CrossEncoder

_reranker: CrossEncoder | None = None


def init_reranker() -> None:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def get_reranker() -> CrossEncoder:
    if _reranker is None:
        init_reranker()
    assert _reranker is not None
    return _reranker


def _rerank_sync(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    reranker = get_reranker()
    pairs = [(query, str(candidate.get("text", ""))) for candidate in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    results: list[dict] = []
    for candidate, score in ranked[:top_k]:
        enriched = dict(candidate)
        enriched["score"] = float(score)
        results.append(enriched)
    return results


async def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, partial(_rerank_sync, query, candidates, top_k)
    )
