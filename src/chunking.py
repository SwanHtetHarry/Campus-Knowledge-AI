"""Split cleaned pages into overlapping passages.

Chunks never cross a page boundary, so every chunk has one exact page to cite.
"""

import re

from src.config import DOCUMENT_TITLES

# "6.13 Examination Rules" is a heading; "6.13.1 Students must ..." is a rule.
HEADING = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?\s+([A-Z][^.;:]{2,60})$")
MIN_WORDS = 12


def find_heading(line: str) -> str | None:
    match = HEADING.match(line)
    if not match:
        return None
    title = match[2].strip()
    # Three-level numbers are usually rules, so require a short title there.
    if match[1].count(".") == 2 and len(title.split()) > 4:
        return None
    return f"{match[1]} {title}"


def split_units(text: str, max_words: int) -> list[str]:
    """Split a page into lines, breaking any line longer than a whole chunk."""
    units = []
    for line in text.splitlines():
        words = line.split()
        for start in range(0, len(words), max_words):
            units.append(" ".join(words[start:start + max_words]))
    return units


def chunk_pages(pages: list[dict], chunk_words: int, overlap: int,
                use_sections: bool = True) -> list[dict]:
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")

    chunks = []
    document, section = None, ""

    for page in pages:
        if page["document"] != document:
            document, section = page["document"], ""

        buffer: list[str] = []
        buffer_section = section
        carried = 0  # lines at the start of buffer repeated from the last chunk
        page_index = 0

        def emit():
            nonlocal page_index
            text = "\n".join(buffer).strip()
            if len(buffer) <= carried or len(text.split()) < MIN_WORDS:
                return
            title = DOCUMENT_TITLES.get(page["document"], page["document"])
            header = f"{title} | {buffer_section}" if buffer_section else title
            chunks.append({
                "chunk_id": f"{page['document']}:p{page['page']}:c{page_index}",
                "document": page["document"], "title": title,
                "page": page["page"], "section": buffer_section, "text": text,
                # The header gives the embedding context the passage may lack.
                "search_text": f"{header}\n{text}",
                "word_count": len(text.split()),
            })
            page_index += 1

        for unit in split_units(page["text"], chunk_words):
            heading = find_heading(unit) if use_sections else None
            if heading:
                # A new section starts a new chunk, unless the current one is tiny.
                if sum(len(l.split()) for l in buffer) >= 40:
                    emit()
                    buffer, carried = [], 0
                section = heading
                if not buffer:
                    buffer_section = section

            size = sum(len(l.split()) for l in buffer)
            if buffer and size + len(unit.split()) > chunk_words:
                emit()
                tail, tail_words = [], 0
                for line in reversed(buffer):
                    if tail_words + len(line.split()) > overlap:
                        break
                    tail.insert(0, line)
                    tail_words += len(line.split())
                buffer, carried = tail, len(tail)
                buffer_section = section
            buffer.append(unit)
        emit()
    return chunks
