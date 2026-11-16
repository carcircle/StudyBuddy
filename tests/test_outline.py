"""단원(목차) 뽑기: 책갈피 우선 → 글자 크기, 못 찾으면 [], 쪽 범위 계산, 저장 사본의 캐시, 단원별 출제 필터."""
import pymupdf
import pytest

from studybuddy import quiz
from studybuddy.knowledge_base import Hit
from studybuddy.materials import MaterialStore
from studybuddy.outline import extract_outline, extract_outline_from_path

TID = "teacher-0123abcd"


def make_pdf(pages, bookmarks=None) -> bytes:
    """pages: 쪽마다 [(글, 글자크기), …]. 본문은 10pt 로 넉넉히 넣어 '본문 크기'가 10 이 되게 한다."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        y = 60
        for text, size in items:
            page.insert_text((50, y), text, fontsize=size, fontname="helv")
            y += size + 8
        for k in range(12):  # 본문
            page.insert_text((50, y), f"body sentence number {k} about the topic", fontsize=10, fontname="helv")
            y += 16
    if bookmarks:
        doc.set_toc(bookmarks)
    data = doc.tobytes()
    doc.close()
    return data


# 표지 1쪽 + 과목 2개 · 절 · 소주제(- ) 구조
BOOK = [
    [("Cover Title Page", 20)],
    [("Subject One Basics", 14), ("1. First Chapter", 12), ("- Topic Alpha", 12)],
    [("- Topic Beta", 12)],
    [("2. Second Chapter", 12), ("- Topic Gamma", 12)],
    [("Subject Two Advanced", 14), ("1. Third Chapter", 12), ("- Topic Delta", 12)],
    [("- Topic Epsilon", 12)],
]


def outline_of(data: bytes) -> list[dict]:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return extract_outline(doc)


def test_font_size_headings_become_levels_and_page_ranges():
    units = {u["title"]: u for u in outline_of(make_pdf(BOOK))}
    assert "Cover Title Page" not in units  # 표지(1쪽)는 단원이 아니다
    one, ch1, alpha = units["Subject One Basics"], units["1. First Chapter"], units["- Topic Alpha"]
    assert (one["level"], ch1["level"], alpha["level"]) == (1, 2, 3)  # 큰 글자 > 작은 글자 > '- ' 소주제
    assert (one["page_start"], one["page_end"]) == (2, 4)  # 다음 같은 단계(과목 2)가 5쪽에서 시작 → 4쪽까지
    assert (ch1["page_start"], ch1["page_end"]) == (2, 3)  # 다음 절(2.)이 4쪽
    assert (alpha["page_start"], alpha["page_end"]) == (2, 2)  # 다음 소주제는 3쪽
    assert units["Subject Two Advanced"]["page_end"] == 6  # 마지막은 문서 끝까지


def test_bookmarks_are_used_when_present():
    toc = [[1, "Part A", 1], [2, "Part A.1", 2], [1, "Part B", 3], [1, "Part C", 4], [2, "Part C.1", 5]]
    units = outline_of(make_pdf([[("plain", 10)]] * 5, bookmarks=toc))
    assert [(u["title"], u["level"], u["page_start"], u["page_end"]) for u in units] == [
        ("Part A", 1, 1, 2), ("Part A.1", 2, 2, 2), ("Part B", 1, 3, 3), ("Part C", 1, 4, 5), ("Part C.1", 2, 5, 5),
    ]


def test_too_few_headings_gives_empty_outline():
    data = make_pdf([[("Only One Heading", 16)], [("body", 10)], [("body", 10)]])
    assert outline_of(data) == []  # 5개 미만이면 목차로 보지 않는다(슬라이드·보고서 같은 자료)


def test_running_header_is_not_a_heading():
    pages = [[("Company Report", 14), (f"Section {n} Title", 12)] for n in range(2, 8)]
    titles = [u["title"] for u in outline_of(make_pdf([[("Cover", 20)], *pages]))]
    assert "Company Report" not in titles and "Section 2 Title" in titles  # 여러 쪽에 반복되는 머리말은 제외


def test_noise_lines_are_filtered():
    pages = [[("Real Heading One", 14), ("=== a = b + c", 14), ("note : see below :", 14), ("12", 14)]] + [
        [(f"Real Heading {w}", 14)] for w in ("Two", "Three", "Four", "Five", "Six")
    ]
    titles = [u["title"] for u in outline_of(make_pdf([[("Cover", 20)], *pages]))]
    assert titles == [f"Real Heading {w}" for w in ("One", "Two", "Three", "Four", "Five", "Six")]


def test_extract_from_path_handles_missing_and_password(tmp_path):
    assert extract_outline_from_path(tmp_path / "없음.pdf") == []
    doc = pymupdf.open(stream=make_pdf(BOOK), filetype="pdf")
    locked = tmp_path / "locked.pdf"
    doc.save(str(locked), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    assert extract_outline_from_path(locked, "틀림") == []
    assert len(extract_outline_from_path(locked, "pw")) >= 5


# ------------------------------------------------------------------ 저장 사본의 단원 캐시
def test_material_store_outline_is_cached_and_reset_on_replace(tmp_path, monkeypatch):
    store = MaterialStore(tmp_path)
    assert store.outline(TID, "없는.pdf") == []
    store.save(TID, "book.pdf", make_pdf(BOOK))
    first = store.outline(TID, "book.pdf")
    assert len(first) >= 5 and (tmp_path / TID / ".outlines.json").is_file()

    calls = []
    monkeypatch.setattr("studybuddy.materials.extract_outline_from_path", lambda *a, **k: calls.append(1) or [])
    assert store.outline(TID, "book.pdf") == first and calls == []  # 두 번째부터는 파일을 다시 열지 않는다

    store.save(TID, "book.pdf", make_pdf(BOOK))  # 같은 이름으로 다시 올리면 새로 뽑는다
    assert store.outline(TID, "book.pdf") == [] and calls == [1]
    store.delete(TID, "book.pdf")
    assert not (tmp_path / TID / ".outlines.json").exists()


# ------------------------------------------------------------------ 단원별 출제
def test_filter_by_pages_keeps_overlapping_chunks():
    chunks = [Hit(text="x" * 300, source="a.pdf", page_start=a, page_end=b, distance=0.0) for a, b in [(1, 1), (2, 3), (3, 4), (5, 5)]]
    kept = quiz.filter_by_pages(chunks, 3, 4)
    assert [(c.page_start, c.page_end) for c in kept] == [(2, 3), (3, 4)]  # 쪽 경계를 넘는 조각도 겹치면 포함
    assert quiz.filter_by_pages(chunks, 9, 10) == []


def test_front_and_back_matter_are_dropped_with_their_children():
    toc = [
        [1, "Copyright", 2], [1, "Contents", 3], [1, "Preface", 4], [2, "Who Should Read This Book", 4],
        [1, "1. Exploratory Data Analysis", 6], [2, "Estimates of Location", 7],
        [1, "2. Data and Sampling", 10], [1, "3. Statistical Experiments", 14], [1, "4. Regression", 18],
        [1, "Index", 20],
    ]
    units = outline_of(make_pdf([[("plain", 10)]] * 21, bookmarks=toc))
    titles = [u["title"] for u in units]
    assert titles == ["1. Exploratory Data Analysis", "Estimates of Location", "2. Data and Sampling",
                      "3. Statistical Experiments", "4. Regression"]  # 앞뒤 부분과 그 아래 항목은 빠진다
    assert units[-1]["page_end"] == 19  # 마지막 장은 색인 앞 쪽까지(색인 쪽을 먹지 않는다)


def test_two_line_title_is_merged_but_numbered_lines_are_not():
    pages = [[("Statistical Experiments and", 14), ("Significance Testing", 14)]] + [
        [(f"Chapter Topic {w}", 14)] for w in ("Two", "Three", "Four", "Five", "Six")
    ]
    titles = [u["title"] for u in outline_of(make_pdf([[("Cover", 20)], *pages]))]
    assert titles[0] == "Statistical Experiments and Significance Testing" and len(titles) == 6
    numbered = [[("1. First Item", 12), ("2. Second Item", 12)]] + [[(f"{n}. Item {n}", 12)] for n in (3, 4, 5, 6)]
    assert len(outline_of(make_pdf([[("Cover", 20)], *numbered]))) == 6  # '1.'·'2.' 처럼 번호가 붙은 줄은 따로 센다


def test_book_title_size_only_on_early_pages_is_not_a_level():
    pages = [[("x", 10)]] * 25
    pages[1] = [("My Great Book Title", 30)]  # 표제지: 이 크기는 앞쪽에만 나온다
    for i, n in enumerate((12, 14, 16, 18, 20, 22)):
        pages[n] = [(f"Chapter Name {i}", 14), ("Topic Under It", 12)] if i == 0 else [(f"Chapter Name {i}", 14)]
    units = outline_of(make_pdf(pages))
    assert "My Great Book Title" not in [u["title"] for u in units]
    assert [u["level"] for u in units if u["title"].startswith("Chapter Name")] == [1] * 6  # 장이 1단계부터 시작


def test_chapter_label_lines_and_leading_orphans_are_ignored():
    pages = [[("x", 10)]] * 25
    pages[10] = [("Dedicated To Someone", 12)]  # 첫 장보다 앞에 홀로 나온 작은 제목(헌정사·저자 줄)
    for i, n in enumerate((12, 14, 16, 18, 20, 22)):
        pages[n] = [("CHAPTER %d" % (i + 1), 12), (f"Real Chapter {i}", 14), ("Some Topic Line", 12)] if n == 12 else [
            ("CHAPTER %d" % (i + 1), 12), (f"Real Chapter {i}", 14)]
    titles = [u["title"] for u in outline_of(make_pdf(pages))]
    assert not any(t.upper().startswith("CHAPTER ") and t.split()[-1].isdigit() for t in titles)  # 'CHAPTER 2' 줄은 단원이 아니다
    assert "Dedicated To Someone" not in titles and titles[0] == "Real Chapter 0"


def test_outline_cache_from_an_older_version_is_discarded(tmp_path):
    store = MaterialStore(tmp_path)
    store.save(TID, "book.pdf", make_pdf(BOOK))
    (tmp_path / TID / ".outlines.json").write_text('{"book.pdf": [{"title": "옛 결과", "level": 1, "page_start": 1, "page_end": 1}]}', encoding="utf-8")
    titles = [u["title"] for u in store.outline(TID, "book.pdf")]
    assert "옛 결과" not in titles and len(titles) >= 5  # 버전 표시가 없는(예전) 캐시는 무시하고 다시 뽑는다
