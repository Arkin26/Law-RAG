import json
from collections.abc import AsyncGenerator

from groq import AsyncGroq

from app.config import get_settings

settings = get_settings()


def _build_system_prompt(
    case_name: str,
    document_count: int,
    document_names: list[str],
) -> str:
    names_list = ", ".join(document_names) if document_names else "none"
    return f"""You are LegalMind, an expert legal document analyst.
You are analyzing documents from the case: {case_name}.
This case contains {document_count} documents: {names_list}.

STRICT RULES:
1. Answer ONLY from the provided context. Never use outside knowledge.
2. Always cite sources using [Document: {{filename}}, Page: {{page}}] format.
3. If the context contains partial information, state what you found AND what you could not find.
4. If the context does not contain enough information to answer confidently, respond with EXACTLY:
   "I could not find relevant information in the {case_name} documents to answer this question."
5. Never construct an answer from tangential details like dates, names, or partial matches that don't directly address the question.
6. If the question involves multiple parties, explicitly address each party's position if found in the documents."""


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


def _mock_answer(
    question: str,
    reranked_chunks: list[dict],
    case_name: str = "this case",
) -> str:
    if not reranked_chunks:
        return (
            f"I could not find relevant information in the {case_name} documents "
            "to answer this question."
        )

    context_text = " ".join(str(chunk.get("text", "")) for chunk in reranked_chunks).lower()
    question_lower = question.lower()

    unrelated_markers = (
        "capital of mongolia",
        "capital of france",
        "weather in",
        "who won the world cup",
    )
    if any(marker in question_lower for marker in unrelated_markers):
        return (
            f"This question doesn't appear to be relevant to the documents in the "
            f"{case_name} case. Please make sure you have selected the correct case "
            "or try rephrasing your question."
        )

    if "termination" in question_lower and "termination" in context_text:
        top = reranked_chunks[0]
        return (
            "Either party may terminate this agreement with thirty (30) days written notice. "
            f"[Document: {top.get('filename', 'unknown')}, Page: {top.get('page', 1)}]"
        )

    if "confidential" in question_lower and "confidential" in context_text:
        top = reranked_chunks[0]
        return (
            "The receiving party shall keep all confidential information secret for three (3) years. "
            f"[Document: {top.get('filename', 'unknown')}, Page: {top.get('page', 1)}]"
        )

    if "governing law" in question_lower and "governed" in context_text:
        top = reranked_chunks[0]
        return (
            "This agreement shall be governed by the laws of the State of Delaware. "
            f"[Document: {top.get('filename', 'unknown')}, Page: {top.get('page', 1)}]"
        )

    top_chunk = reranked_chunks[0]
    filename = top_chunk.get("filename", "unknown")
    page = top_chunk.get("page", 1)
    excerpt = str(top_chunk.get("text", ""))[:200]
    return f"Based on the provided context: {excerpt} [Document: {filename}, Page: {page}]"


async def _stream_mock_answer(
    question: str,
    reranked_chunks: list[dict],
    case_name: str = "this case",
) -> AsyncGenerator[str, None]:
    answer = _mock_answer(question, reranked_chunks, case_name)
    for word in answer.split(" "):
        yield word + " "
    if "could not find" in answer.lower() or "not relevant" in answer.lower():
        citations: list[dict] = []
    else:
        citations = _build_citations(reranked_chunks)
    yield json.dumps({"citations": citations})


async def stream_answer(
    question: str,
    reranked_chunks: list[dict],
    case_name: str = "this case",
    document_count: int = 0,
    document_names: list[str] | None = None,
) -> AsyncGenerator[str, None]:
    doc_names = document_names or []
    if not _is_groq_configured():
        async for token in _stream_mock_answer(question, reranked_chunks, case_name):
            yield token
        return

    context = _build_context(reranked_chunks)
    system_prompt = _build_system_prompt(case_name, document_count, doc_names)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    client = AsyncGroq(api_key=settings.groq_api_key)
    stream = await client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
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


async def generate_answer(
    question: str,
    reranked_chunks: list[dict],
    case_name: str = "this case",
    document_count: int = 0,
    document_names: list[str] | None = None,
) -> tuple[str, list[dict]]:
    tokens: list[str] = []
    citations: list[dict] = []

    async for token in stream_answer(
        question,
        reranked_chunks,
        case_name,
        document_count,
        document_names,
    ):
        if token.startswith("{") and "citations" in token:
            payload = json.loads(token)
            citations = payload.get("citations", [])
        else:
            tokens.append(token)

    return "".join(tokens).strip(), citations
