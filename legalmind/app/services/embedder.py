import asyncio
from functools import partial

import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None


def init_embedder() -> None:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")


def get_embedder() -> SentenceTransformer:
    if _model is None:
        init_embedder()
    assert _model is not None
    return _model


def _encode_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.asarray(embeddings)


async def embed_texts(texts: list[str]) -> np.ndarray:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(_encode_texts, texts))
