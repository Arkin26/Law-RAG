import asyncio
from functools import partial

from sentence_transformers import CrossEncoder

from app.config import get_settings

_reranker: CrossEncoder | None = None


def init_reranker() -> None:
    global _reranker
    if get_settings().low_memory_mode:
        return
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def get_reranker() -> CrossEncoder:
    if _reranker is None:
        init_reranker()
    assert _reranker is not None
    return _reranker


def _select_with_mmr(scored: list[tuple[dict, float]], top_k: int) -> list[dict]:
    selected: list[dict] = []
    represented_docs: set[str] = set()
    remaining = list(scored)

    while len(selected) < top_k and remaining:
        pick_index = None
        for index, (candidate, score) in enumerate(remaining):
            doc_id = str(candidate.get("document_id", ""))
            if doc_id not in represented_docs:
                pick_index = index
                break

        if pick_index is None:
            pick_index = 0

        candidate, score = remaining.pop(pick_index)
        enriched = dict(candidate)
        enriched["score"] = float(score)
        selected.append(enriched)
        represented_docs.add(str(candidate.get("document_id", "")))

    return selected


def retrieval_rank_with_mmr(candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Fallback ranking for low-memory deploys: hybrid retrieval scores + MMR diversity."""
    if not candidates:
        return []

    scored = sorted(
        (
            (
                candidate,
                float(candidate.get("dense_score", candidate.get("score", 0.0))),
            )
            for candidate in candidates
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return _select_with_mmr(scored, top_k)


def rerank_with_mmr(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """
    Score all candidates with cross-encoder, then select top_k using MMR
    to guarantee document diversity across results.
    """
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [(query, str(candidate.get("text", ""))) for candidate in candidates]
    scores = reranker.predict(pairs)

    scored = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return _select_with_mmr(scored, top_k)


async def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    if get_settings().low_memory_mode:
        return retrieval_rank_with_mmr(candidates, top_k=top_k)

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, partial(rerank_with_mmr, query, candidates, top_k)
    )
