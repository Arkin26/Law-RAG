import re
from html import unescape
from pathlib import Path

_PAGE_BREAK_PATTERN = re.compile(
    r"page-break-before\s*:\s*always",
    re.IGNORECASE,
)
_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _clean_html_fragment(fragment: str) -> str:
    text = unescape(_TAG_PATTERN.sub(" ", fragment))
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def parse_html(file_path: str | Path) -> list[dict[str, str | int]]:
    path = Path(file_path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    filename = path.name

    parts = _PAGE_BREAK_PATTERN.split(raw)
    if len(parts) == 1:
        parts = re.split(r"<hr\b", raw, flags=re.IGNORECASE)

    pages: list[dict[str, str | int]] = []
    for page_index, part in enumerate(parts, start=1):
        text = _clean_html_fragment(part)
        if text:
            pages.append(
                {
                    "text": text,
                    "page": page_index,
                    "filename": filename,
                }
            )

    return pages
