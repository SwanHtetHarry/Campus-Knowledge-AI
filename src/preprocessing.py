"""Clean page text: remove website menus, footers and tables of contents,
and rewrite the calendar grid as one dated line per event."""

import re
from datetime import date, timedelta

PAGE_FOOTER = re.compile(r"^\s*\d+\s*\|\s*P a g e\s*$")
TOC_LEADER = re.compile(r"_{6,}")

# Buttons that are never content.
ALWAYS_REMOVE = {
    "Request", "Informatio", "n", "Information", "Request Information",
    "Apply Now", "EN", "TH", "Transfer R", "|",
    "สอบถา", "มข้อมูล", "สอบถามข้อมูล", "สมัครตอนนี้",
}

# Menu entries. Words such as "Library" are also real headings, so these are
# removed only when three or more appear in a row.
MENU_LINES = {
    "Programs", "Admissions", "Campus Life", "News and Events", "About Us",
    "Prospective Students", "Bachelor’s Degree", "Master’s Degree",
    "Doctoral Degree", "Tuition Fees", "Current Students", "Blackboard",
    "Library", "IT Support & Services", "Transportation Services Bangkok",
    "Transportation Services Hua Hin", "Research", "Student Service Hub",
    "Career Services", "Explore Campuses", "Partnerships",
    "University Council", "Alumni", "Work With Us", "University Stipulation",
}

MONTHS = {
    name: number
    for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)
}
MONTH_HEADER = re.compile(rf"^({'|'.join(MONTHS)}) (\d{{4}})$")
THAI = re.compile(r"[\u0E00-\u0E7F]")


def _is_menu(line: str) -> bool:
    # In the scholarships PDF the menus are in Thai and the content is English.
    return line in MENU_LINES or bool(THAI.search(line))


def _remove_menu_runs(lines: list[str]) -> list[str]:
    kept, i = [], 0
    while i < len(lines):
        j = i
        while j < len(lines) and _is_menu(lines[j]):
            j += 1
        if j - i >= 3:
            i = j
            continue
        kept.append(lines[i])
        i += 1
    return kept


def join_times(lines: list[str]) -> list[str]:
    """Merge a run of timetable cells into one line, in time order."""
    result, times = [], []

    def flush():
        if times:
            ordered = sorted(times, key=lambda t: tuple(map(int, t.split(":"))))
            result.append("Departure times: " + ", ".join(ordered))
            times.clear()

    for line in lines:
        if re.fullmatch(r"\d{1,2}:\d{2}", line):
            times.append(line)
        else:
            flush()
            result.append(line)
    flush()
    return result


def is_table_of_contents(text: str) -> bool:
    return len(TOC_LEADER.findall(text)) >= 5


def parse_calendar_grid(lines: list[str]) -> list[str]:
    """Turn a month grid into lines like
    'Friday January 15, 2027 (Week 8): Last day of Online Withdrawal'.

    PDF extraction loses the grid, so a cell's date and event drift apart.
    Each number starts a new cell; the text after it belongs to that date.
    """
    events: list[str] = []
    month_start = current = None
    previous_day, rolled_over = 0, False
    week, words = "", []

    def flush():
        if current and words:
            text = " ".join(words).lstrip("- ")
            text = re.sub(r"\s+- ", "; ", text)
            text = re.sub(r"(\w)- ?(?=[a-z])", r"\1-", text)
            label = f"{current:%A %B} {current.day}, {current.year}"
            events.append(f"{label}{f' ({week})' if week else ''}: {text}")

    for line in lines:
        header = MONTH_HEADER.match(line)
        if header:
            flush()
            month_start = date(int(header[2]), MONTHS[header[1]], 1)
            current, words, previous_day, rolled_over, week = None, [], 0, False, ""
        elif month_start is None or line in {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"}:
            continue
        elif line.startswith("Approved by"):
            break
        elif line.isdigit() and 1 <= int(line) <= 31:
            flush()
            words, day = [], int(line)
            if previous_day == 0 and day > 22:
                # Leading cells that belong to the previous month.
                last = month_start - timedelta(days=1)
                current = last.replace(day=day)
            else:
                if current and current >= month_start and day < previous_day:
                    rolled_over = True
                base = month_start
                if rolled_over:
                    base = (month_start + timedelta(days=32)).replace(day=1)
                current = base.replace(day=day)
                previous_day = day
            if current.weekday() == 6:  # Sunday starts a new week row
                week = ""
        elif re.fullmatch(r"WEEK \d+", line):
            week = line.title()
        else:
            words.append(line)
    flush()
    return events


def clean_page(document: str, text: str) -> str:
    """Return cleaned text, or an empty string if the page has no content."""
    if is_table_of_contents(text):
        return ""

    lines = [re.sub(r"[\s\u200b]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not PAGE_FOOTER.match(line)]

    if document == "academic_calendar.pdf" and any(MONTH_HEADER.match(l) for l in lines):
        return "\n".join(parse_calendar_grid(lines))

    if document != "student_handbook_2024.pdf":
        lines = [line for line in lines if line not in ALWAYS_REMOVE]
        lines = _remove_menu_runs(lines)
        lines = [l for l in lines if not l.startswith("© Copyright")]
        lines = join_times(lines)

    return "\n".join(lines)


def clean_pages(pages: list[dict]) -> list[dict]:
    cleaned = []
    for page in pages:
        text = clean_page(page["document"], page.get("layout_text", page["text"]))
        cleaned.append({"document": page["document"], "page": page["page"], "text": text,
                        "word_count": len(text.split()), "character_count": len(text)})
    return cleaned
