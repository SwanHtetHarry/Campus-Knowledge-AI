"""Read PDFs into one record per page, keeping document name and page number."""

from pathlib import Path

import pymupdf

# Only the handbook has ruled tables. In the web-page and brochure PDFs, layout
# lines are mistaken for tables, and the calendar has its own parser.
TABLE_DOCUMENTS = {"student_handbook_2024.pdf"}
HEADER_WORDS = {"No.", "Percentage Grade", "Course Code", "Grade", "Program"}


def table_to_lines(rows: list[list[str | None]]) -> list[str]:
    """Write each row as one line, 'Column: value; Column: value'.

    Plain extraction puts every cell on its own line, so a reader (or an LLM)
    cannot tell which grade belongs to which percentage.
    """
    rows = [[" ".join((cell or "").split()) for cell in row] for row in rows]
    header = rows[0] if rows and rows[0][0] in HEADER_WORDS else None
    lines = []
    for row in rows[1:] if header else rows:
        if header:
            cells = [f"{h}: {c}" for h, c in zip(header, row) if c and h != "No."]
        else:
            cells = [c for c in row if c]
        if cells:
            lines.append("; ".join(cells))
    return lines


def text_with_tables(page: pymupdf.Page) -> str:
    tables = [(pymupdf.Rect(t.bbox), table_to_lines(t.extract())) for t in page.find_tables().tables]
    lines, written = [], set()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            box = pymupdf.Rect(line["bbox"])
            centre = (box.tl + box.br) / 2
            inside = next((i for i, (area, _) in enumerate(tables) if centre in area), None)
            if inside is None:
                lines.append("".join(span["text"] for span in line["spans"]))
            elif inside not in written:
                written.add(inside)
                lines += tables[inside][1]
    return "\n".join(lines)


def extract_pages(raw_dir: Path) -> list[dict]:
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")

    pages = []
    for pdf_file in pdf_files:
        with pymupdf.open(pdf_file) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = page.get_text()
                layout_text = text_with_tables(page) if pdf_file.name in TABLE_DOCUMENTS else text
                pages.append(
                    {
                        "document": pdf_file.name,
                        "page": page_number,
                        "text": text,
                        "layout_text": layout_text,
                        "word_count": len(text.split()),
                        "character_count": len(text),
                    }
                )
    return pages
