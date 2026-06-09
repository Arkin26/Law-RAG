from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: list[dict[str, str | int]]) -> list[dict[str, str | int]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=100,
        length_function=len,
    )
    chunks: list[dict[str, str | int]] = []

    for page in pages:
        page_text = str(page["text"])
        page_number = int(page["page"])
        filename = str(page["filename"])
        page_chunks = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks):
            if not chunk_text.strip():
                continue
            chunks.append(
                {
                    "text": chunk_text,
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "filename": filename,
                }
            )

    return chunks
