"""자료의 단원(목차) 뽑기. 단원별 퀴즈의 바탕이 된다.

방법 (위에서부터 시도하고, 못 찾으면 다음으로):
1. PDF 책갈피(북마크)가 있으면 그대로 쓴다 — 가장 정확하고 비용이 없다.
2. 책갈피가 없고 앞쪽에 '글자로 된 목차 쪽'이 있으면 그 목차를 읽는다 — "제목 ..... 쪽번호" 줄을 모아 들여쓰기로 단계를 정하고,
   책에 인쇄된 쪽 번호를 PDF 쪽 번호로 바꾼다(본문에서 제목이 나오는 쪽을 찾아 차이를 구함). 맞춰 보다 어긋나면 이 방법은 버린다.
3. 그것도 안 되면 '글자 크기'로 제목을 찾는다 — 본문(가장 많이 쓰인 크기)보다 확실히 큰 짧은 줄이 제목이고,
   큰 크기일수록 높은 단계(과목 > 장 > 절)다. 내 요약노트 PDF 3종은 책갈피가 없고 목차 쪽이 그림이라 이 방법으로 뽑는다.
   (Gemini 로 목차를 읽히는 방법은 목차 쪽이 글자가 아닌 그림이면 못 쓰고, 호출 비용도 든다.)
못 찾으면(5개 미만) 빈 목록을 돌려주고, 화면은 '전체 범위 출제'만 보여준다. 수작업 보정 없이 어림짐작으로 찾으므로 틀린 제목이 섞일 수 있다.

돌려주는 단원: {"title", "level"(1~3), "page_start", "page_end"} 의 목록(문서 순서). page_end 는 다음 같은/더 높은 단계 제목 앞 쪽까지.
"""
from __future__ import annotations

import re
from collections import Counter

import pymupdf  # PyMuPDF

OUTLINE_VERSION = 3  # 추출 규칙을 바꾸면 올린다 → 저장해 둔 예전 결과(materials 의 .outlines.json)를 버리고 다시 뽑는다
MAX_LEVEL = 3
MIN_UNITS = 5  # 이보다 적게 찾으면 목차로 보지 않는다(슬라이드 자료처럼 제목 구조가 없는 PDF 의 우연한 큰 글자를 거른다)
HEADING_MARGIN = 1.5  # 본문보다 이만큼(pt) 이상 커야 제목 후보
MAX_TITLE_CHARS = 60
MAX_HEADER_REPEAT = 3  # 같은 글이 이만큼 이상의 쪽에 나오면 제목이 아니라 머리말·꼬리말

_ALLOWED = re.compile(r"^[가-힣A-Za-z0-9 .,()·:\-–~/&+'\"%?!→<>\[\]ㆍ]+$")
_LETTERS = re.compile(r"[가-힣A-Za-z]")
# 가르치거나 문제 낼 내용이 아닌 앞뒤 부분(표제지·저작권·목차·머리말·색인 등). 제목이 이 말로 시작하면 단원에서 뺀다
_FRONT_BACK = re.compile(
    r"^(?:cover|title page|half title|copyright(?: page)?|dedication|table of contents|contents|preface|foreword|"
    r"acknowledg(?:e)?ments?|about the authors?|about this book|colophon|index|bibliography|"
    r"표지|판권|저작권|목차|차례|머리말|서문|감사의 말|색인|찾아보기|참고문헌)(?=\s|:|$)",
    re.IGNORECASE,
)
_LABEL_ONLY = re.compile(r"^(?:chapter|part|appendix|section|unit|lesson)\s+[0-9IVXivx]+$", re.IGNORECASE)
_BULLET = re.compile(r"^[-·•▪▫]\s+")
_SUBJECT = re.compile(r"^\d+\s*과목$")  # "1과목" 과 과목 이름이 두 줄로 나뉜 경우를 합치기 위해


def _clean_title(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _from_bookmarks(doc: pymupdf.Document) -> list[dict]:
    try:
        toc = doc.get_toc(simple=True)
    except Exception:
        return []
    units = []
    for level, title, page in toc:
        title = _clean_title(str(title))
        if title and 1 <= page <= doc.page_count and 1 <= level <= MAX_LEVEL:
            units.append({"title": title, "level": int(level), "page_start": int(page)})
    return units if len(units) >= MIN_UNITS else []


def _is_heading_text(text: str) -> bool:
    if not 2 <= len(text) <= MAX_TITLE_CHARS or "\n" in text:
        return False
    if not _ALLOWED.match(text) or len(_LETTERS.findall(text)) < 2:
        return False  # 수식·기호 조각·쪽 번호("01") 같은 것
    if _LABEL_ONLY.match(text):
        return False  # "CHAPTER 2" 처럼 번호만 있는 줄(바로 아래 줄이 진짜 제목)
    return not (text.endswith(":") or "=" in text or text.startswith("("))  # "(3) 향상도 :" 같은 수식 설명


_NUMBERED_OR_BULLET = re.compile(r"^(?:\d+[.)]|[-·•▪▫])\s")
EARLY_PAGES = 10  # 앞쪽(표제지·저작권·목차·머리말)으로 보는 쪽 수 — 이 안에서만 나오는 큰 글자 크기는 책 제목 등이라 제목 단계로 치지 않는다
LINE_GAP = 0.9  # 같은 크기의 두 줄 사이가 글자 크기의 이만큼 이하면 한 제목이 두 줄로 나뉜 것으로 본다


def _from_fonts(doc: pymupdf.Document) -> list[dict]:
    lines: list[tuple[int, float, bool, str, float, float]] = []  # (쪽, 글자 크기, 굵게, 글, 위 y, 아래 y)
    chars: Counter[float] = Counter()
    for pno, page in enumerate(doc, start=1):
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(s["text"] for s in spans)
                if not text.strip():
                    continue
                for s in spans:
                    chars[round(s["size"] * 2) / 2] += len(s["text"].strip())
                size = round(max(s["size"] for s in spans) * 2) / 2
                bold = any(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
                _, y0, _, y1 = line["bbox"]
                lines.append((pno, size, bold, _clean_title(text), y0, y1))
    if not chars:
        return []
    body = chars.most_common(1)[0][0]

    cands: list[tuple[int, float, bool, str, float, float]] = []
    for pno, size, bold, text, y0, y1 in lines:
        if size < body + HEADING_MARGIN or not _is_heading_text(text):
            continue
        if pno == 1 and doc.page_count > 5:
            continue  # 표지(개정 버전·저작권 문구)
        if _BULLET.match(text) and bold:
            continue  # "- 과목 및 내용" 같은 목차·안내 쪽의 굵은 항목
        if cands and cands[-1][0] == pno and cands[-1][1] == size:
            prev = cands[-1]
            if _SUBJECT.match(prev[3]):
                cands[-1] = (pno, size, bold, f"{prev[3]} {text}", prev[4], y1)  # "1과목" + "빅데이터 분석 기획"
                continue
            two_lines = (
                y0 - prev[5] <= size * LINE_GAP and not _NUMBERED_OR_BULLET.match(text)
                and not _NUMBERED_OR_BULLET.match(prev[3]) and not prev[3].endswith((".", ":", "?", "!"))
                and len(prev[3]) + 1 + len(text) <= MAX_TITLE_CHARS
            )
            if two_lines:  # 긴 제목이 두 줄로 나뉜 경우("Statistical Experiments and" + "Significance Testing")
                cands[-1] = (pno, size, bold, f"{prev[3]} {text}", prev[4], y1)
                continue
        cands.append((pno, size, bold, text, y0, y1))

    if doc.page_count > 2 * EARLY_PAGES:  # 앞쪽에서만 쓰인 글자 크기(책 제목 등)는 제목 단계가 아니다
        later_sizes = {c[1] for c in cands if c[0] > EARLY_PAGES}
        cands = [c for c in cands if c[0] > EARLY_PAGES or c[1] in later_sizes]

    pages_of: dict[str, set[int]] = {}
    for pno, _, _, text, _, _ in cands:
        pages_of.setdefault(text, set()).add(pno)
    cands = [c for c in cands if len(pages_of[c[3]]) < MAX_HEADER_REPEAT]  # 반복되는 머리말 제거

    sizes = sorted({c[1] for c in cands}, reverse=True)
    units = []
    for pno, size, _, text, _, _ in cands:
        level = sizes.index(size) + 1
        if _BULLET.match(text):
            if level == 1:
                continue  # 가장 큰 단계에 '- ' 항목이 오는 건 목차·안내 쪽
            level += 1  # 같은 크기라도 '- ' 로 시작하면 한 단계 아래(소주제)
        if level <= MAX_LEVEL:
            units.append({"title": text, "level": level, "page_start": pno})
    return units if len(units) >= MIN_UNITS else []


# ---------------------------------------------------------------- 목차 쪽 읽기
TOC_SCAN_PAGES = 40  # 앞에서 이 쪽 수까지만 목차 쪽을 찾는다
TOC_MIN_ENTRIES_PER_PAGE = 6  # 목차 줄("제목 …… 숫자")이 이만큼 이상이고 쪽의 줄 대부분이면 목차 쪽
TOC_MAX_OFFSET = 80  # 인쇄 쪽 번호와 PDF 쪽 번호의 차이는 이 범위 안
TOC_MIN_VOTES = 3  # 쪽 번호 차이를 정할 때 같은 값에 투표한 제목이 최소 이만큼
TOC_MAX_BACKWARD = 0.1  # 쪽 번호가 앞으로 되돌아가는 줄이 이 비율보다 많으면 목차가 아닌 것으로 본다
_LEADER = re.compile(r"[\s.·…]+$")  # 줄 끝의 점선(". . . . ." 또는 "......")
_LEAD_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*\.?|chapter\s+\d+\.?)\s+(?=\S)", re.IGNORECASE)


def _page_lines(page: pymupdf.Page) -> list[tuple[float, str]]:
    """쪽의 글을 눈에 보이는 줄 단위로 모은다: (줄 왼쪽 x, 글). 같은 높이의 낱말을 왼쪽부터 이어 붙인다."""
    words = sorted(page.get_text("words"), key=lambda w: (round(w[1] / 3), w[0]))
    rows: dict[int, list[tuple[float, str]]] = {}
    for x0, y0, _, _, text, *_ in words:
        rows.setdefault(round(y0 / 3), []).append((x0, text))
    return [(r[0][0], " ".join(t for _, t in r)) for _, r in sorted(rows.items()) for r in [sorted(r)]]


def _toc_entry(line: str) -> tuple[str, int] | None:
    """"제목 ……… 123" 형태의 줄이면 (제목, 123). 쪽 번호가 아라비아 숫자가 아니면(머리말의 xiii 등) None."""
    parts = line.rsplit(None, 1)
    if len(parts) != 2 or not parts[1].isdigit() or len(parts[1]) > 4:
        return None
    title = _clean_title(_LEADER.sub("", parts[0]))
    if len(_LETTERS.findall(title)) < 2 or len(title) > 3 * MAX_TITLE_CHARS:
        return None
    return title, int(parts[1])


def _toc_pages(doc: pymupdf.Document) -> list[tuple[int, list[tuple[float, str, int]]]]:
    """앞쪽에서 목차 쪽들(연속)을 찾아 [(쪽, [(x, 제목, 인쇄 쪽번호)])] 로 돌려준다. 못 찾으면 []."""
    runs: list[list[tuple[int, list[tuple[float, str, int]]]]] = []
    current: list[tuple[int, list[tuple[float, str, int]]]] = []
    for pno in range(1, min(doc.page_count, TOC_SCAN_PAGES) + 1):
        lines = [(x, t) for x, t in _page_lines(doc[pno - 1]) if len(t.split()) >= 2]
        entries = [(x, *e) for x, t in lines if (e := _toc_entry(t))]
        if len(entries) >= TOC_MIN_ENTRIES_PER_PAGE and len(entries) >= 0.5 * len(lines):
            current.append((pno, entries))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return max(runs, key=lambda r: sum(len(e) for _, e in r), default=[])


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'").replace("\u2018", "'")).strip().lower()


def _from_toc(doc: pymupdf.Document) -> list[dict]:
    toc_pages = _toc_pages(doc)
    if not toc_pages:
        return []
    entries = [e for _, es in toc_pages for e in es]  # (x, 제목, 인쇄 쪽번호) 목차 순서
    if len(entries) < MIN_UNITS:
        return []
    backward = sum(1 for a, b in zip(entries, entries[1:]) if b[2] < a[2])
    if backward > TOC_MAX_BACKWARD * len(entries):
        return []  # 쪽 번호가 뒤죽박죽이면 목차가 아니라 다른 표다

    # 인쇄 쪽 번호 → PDF 쪽 번호: 본문에서 제목이 처음 나오는 쪽과의 차이를 모아 가장 많은 값을 쓴다
    last_toc = toc_pages[-1][0]
    texts = {p: _norm_text(doc[p - 1].get_text()) for p in range(last_toc + 1, doc.page_count + 1)}
    title_counts = Counter(_norm_text(t) for _, t, _ in entries)
    votes: Counter[int] = Counter()
    candidates = [e for e in entries if len(_norm_text(e[1])) >= 10 and title_counts[_norm_text(e[1])] == 1]
    step = max(1, len(candidates) // 30)
    for _, title, printed in candidates[::step]:
        key = _norm_text(_LEAD_NUMBER.sub("", title))
        for p in range(last_toc + 1, doc.page_count + 1):
            if 0 <= p - printed <= TOC_MAX_OFFSET and key in texts[p]:
                votes[p - printed] += 1
                break
    if not votes:
        return []
    offset, count = votes.most_common(1)[0]
    if count < TOC_MIN_VOTES:
        return []

    # 단계: 줄의 왼쪽 x(들여쓰기)가 가까운 것끼리 묶어 왼쪽부터 1, 2, 3 단계
    xs = sorted({round(x) for x, _, _ in entries})
    group_starts = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 4]
    level_of = lambda x: max(i for i, g in enumerate(group_starts, start=1) if round(x) >= g)  # noqa: E731

    units = []
    for x, title, printed in entries:
        level = level_of(x)
        title = _clean_title(_LEAD_NUMBER.sub("", title)) or title
        page = printed + offset
        if level > MAX_LEVEL or not 1 <= page <= doc.page_count or not _is_heading_text(title):
            continue
        key = _norm_text(title)
        if len(key) >= 10 and title_counts[_norm_text(title)] <= 1:  # 가까운 쪽에서 제목이 실제로 보이면 그 쪽으로 맞춘다
            near = [p for p in range(max(last_toc + 1, page - 2), min(doc.page_count, page + 3) + 1) if key in texts.get(p, "")]
            if near:
                page = min(near, key=lambda p: (abs(p - page), p))
        units.append({"title": title, "level": level, "page_start": page})
    return units if len(units) >= MIN_UNITS else []


def _finish(units: list[dict], total_pages: int) -> list[dict]:
    """page_end 채우기: 다음 '같거나 더 높은 단계' 제목이 시작하는 쪽의 앞 쪽까지(같은 쪽에서 시작하면 그 쪽만)."""
    for i, u in enumerate(units):
        end = total_pages
        for nxt in units[i + 1:]:
            if nxt["level"] <= u["level"]:
                end = nxt["page_start"] - 1
                break
        u["page_end"] = max(u["page_start"], end)
    return units


def extract_outline(doc: pymupdf.Document) -> list[dict]:
    """책갈피 → 목차 쪽 → 글자 크기 순으로 단원 목록을 만든다. 못 찾으면 []."""
    units = _from_bookmarks(doc) or _from_toc(doc) or _from_fonts(doc)
    if not units:
        return []
    units = _finish(units, doc.page_count)  # 쪽 범위는 앞뒤 부분을 빼기 전에 계산한다(색인·목차도 경계로 쓰여야 마지막 장이 그 쪽까지 늘어나지 않는다)
    top = min(u["level"] for u in units)
    first_top = next((i for i, u in enumerate(units) if u["level"] == top), 0)
    units = units[first_top:]  # 첫 최상위 제목보다 앞에 홀로 나온 하위 항목(저자 이름 줄·헌정사 등)은 단원이 아니다
    kept, skip_level = [], None  # 빼는 제목 아래의 하위 항목(예: 머리말 속 소제목)도 같이 뺀다
    for u in units:
        if skip_level is not None and u["level"] > skip_level:
            continue
        skip_level = u["level"] if _FRONT_BACK.match(u["title"]) else None
        if skip_level is None:
            kept.append(u)
    return kept


def extract_outline_from_path(path, password: str = "") -> list[dict]:
    """저장된 PDF 파일에서 단원 목록. 열 수 없거나 비밀번호가 안 맞으면 []."""
    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass and not doc.authenticate(password or ""):
                return []
            return extract_outline(doc)
    except Exception:
        return []
