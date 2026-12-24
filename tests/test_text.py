"""Cleaning and chunking rules. No PDFs or models needed."""

import pytest

from src.chunking import chunk_pages, find_heading
from src.extraction import table_to_lines
from src.preprocessing import clean_page, parse_calendar_grid


def test_page_footer_is_removed():
    assert clean_page("student_handbook_2024.pdf", "24 | P a g e \n6.6 Refunds\n") == "6.6 Refunds"


def test_contents_page_is_dropped():
    assert clean_page("student_handbook_2024.pdf", "5.1 Rules ________ 4\n" * 6) == ""


def test_menu_run_is_removed_but_real_heading_stays():
    text = "Library\nFind resources here.\nBlackboard\nLibrary\nResearch\nAlumni"
    assert clean_page("campus_life.pdf", text) == "Library\nFind resources here."


def test_timetable_is_sorted():
    assert clean_page("campus_life.pdf", "From\n9:15\n7:45\n11:30") == "From\nDeparture times: 7:45, 9:15, 11:30"


def test_calendar_event_gets_its_full_date():
    lines = "January 2027|14|15|- Last day of|Withdrawal|16".split("|")
    assert parse_calendar_grid(lines) == ["Friday January 15, 2027: Last day of Withdrawal"]


def test_calendar_handles_days_outside_the_month():
    lines = "December 2026|30|Before|1|31|Eve|1|New Year|2".split("|")
    assert parse_calendar_grid(lines) == [
        "Monday November 30, 2026: Before",
        "Thursday December 31, 2026: Eve",
        "Friday January 1, 2027: New Year",
    ]


def test_heading_versus_numbered_rule():
    assert find_heading("6.13 Examination Rules") == "6.13 Examination Rules"
    assert find_heading("6.13.2 Students are required to arrive at the exam room") is None


def make_page(text, page=1):
    return {"document": "student_handbook_2024.pdf", "page": page, "text": text}


def test_chunks_respect_size_and_keep_their_page():
    lines = "\n".join(f"line {i} has exactly six words" for i in range(60))
    chunks = chunk_pages([make_page(lines, 3), make_page(lines, 4)], 50, 12)
    assert max(c["word_count"] for c in chunks) <= 50
    assert {c["page"] for c in chunks} == {3, 4}
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_chunks_overlap_and_lose_nothing():
    lines = [f"line {i} has exactly six words" for i in range(40)]
    chunks = chunk_pages([make_page("\n".join(lines))], 50, 12)
    assert set(chunks[0]["text"].splitlines()) & set(chunks[1]["text"].splitlines())
    assert {l for c in chunks for l in c["text"].splitlines()} == set(lines)


def test_section_continues_on_the_next_page():
    body = "word " * 30
    chunks = chunk_pages([make_page(f"6.6 Refunds\n{body}"), make_page(body, 2)], 120, 30)
    assert chunks[1]["section"] == "6.6 Refunds"


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_pages([], 50, 50)


def test_table_rows_keep_their_columns_together():
    rows = [["Percentage Grade", "Letter\nGrade"], ["80% - 84%", "B+"], ["", None]]
    assert table_to_lines(rows) == ["Percentage Grade: 80% - 84%; Letter Grade: B+"]
