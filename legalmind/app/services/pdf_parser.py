from pathlib import Path

import fitz


def parse_pdf(file_path: str | Path) -> list[dict[str, str | int]]:
    path = Path(file_path)
    filename = path.name
    pages: list[dict[str, str | int]] = []

    with fitz.open(path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    {
                        "text": text,
                        "page": page_index + 1,
                        "filename": filename,
                    }
                )

    return pages
