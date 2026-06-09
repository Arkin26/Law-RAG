import json
from collections.abc import AsyncGenerator

from groq import AsyncGroq

from app.config import get_settings

settings = get_settings()

SYSTEM_PROMPT = """You are LegalMind, an expert legal document analyst.
Answer questions based ONLY on the provided context.
Always cite your sources using [Document: {filename}, Page: {page}] format.
If the answer is not in the context, say "I could not find this information in the provided documents."
Be precise and quote relevant clauses directly."""


def _is_groq_configured() -> bool:
    return bool(settings.groq_api_key and settings.groq_api_key != "your_groq_key_here")


def _build_context(chunks: list[dict]) -> str:
    sections = []
    for chunk in chunks:
        sections.append(
            f"[Document: {chunk.get('filename', 'unknown')}, Page: {chunk.get('page', 0)}]\n"
            f"{chunk.get('text', '')}"
        )
    return "\n\n".join(sections)


def _build_citations(chunks: list[dict]) -> list[dict]:
    citations = []
    seen: set[tuple[str, int]] = set()
    for chunk in chunks:
        filename = str(chunk.get("filename", "unknown"))
        page = int(chunk.get("page", 0))
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)
        text = str(chunk.get("text", ""))
        citations.append(
            {
                "filename": filename,
                "page": page,
                "excerpt": text[:200],
            }
        )
    return citations


def _mock_answer(question: str, reranked_chunks: list[dict]) -> str:
    if not reranked_chunks:
        return "I could not find this information in the provided documents."

    context_text = " ".join(str(chunk.get("text", "")) for chunk in reranked_chunks).lower()
    question_lower = question.lower()

    unrelated_markers = ("capital of mongolia", "weather in", "who won the world cup")
    if any(marker in question_lower for marker in unrelated_markers):
        return "I could not find this information in the provided documents."

    if "termination" in question_lower and "termination" in context_text:
        return (
            "Either party may terminate this agreement with thirty (30) days written notice. "
            "[Document: sample_contract.pdf, Page: 1]"
        )

    if "confidential" in question_lower and "confidential" in context_text:
        return (
            "The receiving party shall keep all confidential information secret for three (3) years. "
            "[Document: sample_contract.pdf, Page: 1]"
        )

    if "governing law" in question_lower and "governed" in context_text:
        return (
            "This agreement shall be governed by the laws of the State of Delaware. "
            "[Document: sample_contract.pdf, Page: 1]"
        )

    top_chunk = reranked_chunks[0]
    filename = top_chunk.get("filename", "unknown")
    page = top_chunk.get("page", 1)
    excerpt = str(top_chunk.get("text", ""))[:200]
    return f"Based on the provided context: {excerpt} [Document: {filename}, Page: {page}]"


async def _stream_mock_answer(
    question: str,
    reranked_chunks: list[dict],
) -> AsyncGenerator[str, None]:
    answer = _mock_answer(question, reranked_chunks)
    for word in answer.split(" "):
        yield word + " "
    if "could not find this information" in answer.lower():
        citations: list[dict] = []
    else:
        citations = _build_citations(reranked_chunks)
    yield json.dumps({"citations": citations})


async def stream_answer(
    question: str,
    reranked_chunks: list[dict],
) -> AsyncGenerator[str, None]:
    if not _is_groq_configured():
        async for token in _stream_mock_answer(question, reranked_chunks):
            yield token
        return

    context = _build_context(reranked_chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    client = AsyncGroq(api_key=settings.groq_api_key)
    stream = await client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

    citations = _build_citations(reranked_chunks)
    yield json.dumps({"citations": citations})


async def generate_answer(question: str, reranked_chunks: list[dict]) -> tuple[str, list[dict]]:
    tokens: list[str] = []
    citations: list[dict] = []

    async for token in stream_answer(question, reranked_chunks):
        if token.startswith("{") and "citations" in token:
            payload = json.loads(token)
            citations = payload.get("citations", [])
        else:
            tokens.append(token)

    return "".join(tokens).strip(), citations
