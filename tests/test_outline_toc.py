"""목차 쪽 읽기: '제목 ..... 쪽번호' 줄 → 단원(단계는 들여쓰기, 쪽은 인쇄 번호→PDF 번호 보정). 어긋나면 쓰지 않는다."""
import pymupdf

from studybuddy.outline import OUTLINE_VERSION, extract_outline

CHAPTERS = {
    "Alpha Concepts Overview": ["Basic Alpha Terminology", "Alpha Measurement Methods", "Alpha Common Pitfalls"],
    "Beta Distributions Primer": ["Beta Shape Parameters", "Beta Sampling Procedures", "Beta Practical Examples"],
    "Gamma Regression Models": ["Gamma Linear Fitting", "Gamma Residual Analysis", "Gamma Model Selection"],
    "Delta Classification Tasks": ["Delta Decision Boundaries", "Delta Error Tradeoffs", "Delta Ensemble Methods"],
    "Epsilon Clustering Methods": ["Epsilon Distance Measures", "Epsilon Group Formation", "Epsilon Cluster Validity"],
    "Zeta Dimension Reduction": ["Zeta Variance Explained", "Zeta Component Loading", "Zeta Practical Guidance"],
}


def book(offset=3, prefix="", extra_toc=(), body_headings=True, shuffle_numbers=False):
    """앞표지(1쪽) + 목차(2쪽) + 빈 쪽들 + 본문. 본문 인쇄 쪽 1 은 PDF 쪽 offset+1."""
    entries = []  # (x, 제목, 인쇄 쪽, 본문에 나올 제목)
    printed = 1
    for i, (chapter, sections) in enumerate(CHAPTERS.items(), start=1):
        entries.append((72, f"{prefix and f'{i}. '}{chapter}", printed, chapter))
        for sec in sections:
            printed += 2
            entries.append((86, sec, printed, sec))
        printed += 3
    total_printed = printed
    doc = pymupdf.open()
    for _ in range(offset + total_printed):
        doc.new_page()
    doc[0].insert_text((72, 100), "Some Book Title", fontsize=20)
    toc_page = doc[1]
    toc_page.insert_text((72, 60), "Table of Contents", fontsize=14)
    y = 90
    for k, (x, title, pg, _) in enumerate(entries):
        shown = (total_printed - pg) if shuffle_numbers and k % 2 else pg
        toc_page.insert_text((x, y), f"{title} . . . . . . . . . . . . {shown}", fontsize=10)
        y += 14
    for x, title, pg in extra_toc:
        toc_page.insert_text((x, y), f"{title} . . . . . . . . . . . . {pg}", fontsize=10)
        y += 14
    for p in range(offset + total_printed):
        page = doc[p]
        if p >= offset:
            for x, title, pg, heading in entries:
                if body_headings and pg == p - offset + 1:
                    page.insert_text((72, 80), heading, fontsize=10)
            page.insert_text((72, 140), "plain body sentence without any number", fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data, entries


def units_of(data):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return extract_outline(doc)


def test_toc_page_gives_levels_and_pdf_pages():
    data, entries = book(offset=3)
    units = {u["title"]: u for u in units_of(data)}
    assert len(units) == 24
    ch = units["Beta Distributions Primer"]
    assert ch["level"] == 1 and ch["page_start"] == 3 + 10  # 인쇄 쪽 10 → PDF 쪽 13
    sec = units["Beta Sampling Procedures"]
    assert sec["level"] == 2 and sec["page_start"] == 3 + 14  # 인쇄 쪽 14
    assert ch["page_end"] == units["Gamma Regression Models"]["page_start"] - 1  # 다음 장 시작 앞까지
    assert sec["page_end"] == units["Beta Practical Examples"]["page_start"] - 1


def test_offset_is_found_whatever_it_is():
    for offset in (0, 5, 12):
        units = {u["title"]: u for u in units_of(book(offset=offset)[0])}
        assert units["Alpha Concepts Overview"]["page_start"] == offset + 1


def test_leading_chapter_numbers_are_removed_from_titles():
    units = {u["title"] for u in units_of(book(prefix="n")[0])}
    assert "Alpha Concepts Overview" in units and not any(t[0].isdigit() for t in units)


def test_front_matter_with_roman_numerals_and_index_are_dropped():
    data, _ = book(extra_toc=[(72, "Index", 99)])
    titles = {u["title"] for u in units_of(data)}
    assert "Index" not in titles and len(titles) == 24


def test_toc_that_does_not_match_the_body_is_ignored():
    data, _ = book(body_headings=False)  # 본문에서 제목을 못 찾으니 쪽 번호를 믿을 수 없다
    assert units_of(data) == []


def test_page_numbers_jumping_around_are_not_a_toc():
    data, _ = book(shuffle_numbers=True)
    assert units_of(data) == []


def test_bookmarks_come_first():
    data, _ = book()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        doc.set_toc([[1, f"Bookmark {i}", 4 + i] for i in range(6)])
        units = extract_outline(doc)
    assert units[0]["title"] == "Bookmark 0"


def test_a_short_numbered_list_is_not_a_toc():
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(["Agenda items for today", "Intro to the plan 3", "Budget review 7", "Next steps 9"]):
        page.insert_text((72, 80 + 14 * i), line, fontsize=10)
    for _ in range(3):
        doc.new_page()
    assert extract_outline(doc) == []


def test_cache_version_was_bumped_for_the_new_rule():
    assert OUTLINE_VERSION >= 3
