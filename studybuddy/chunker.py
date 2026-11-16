"""청킹 (3번 문서 처리 - 청킹).

규칙(발표/면접에서 설명할 수 있도록 단순하게 유지):
  1. 페이지 텍스트를 빈 줄 기준 '문단'으로 나눈다.
  2. 문단이 max_chars 보다 길면 문장(마침표/물음표/느낌표/줄바꿈) 단위로 쪼갠다.
     그래도 긴 문장은 max_chars 길이로 강제 분할한다.  → 모든 조각은 max_chars 이하.
  3. 조각을 순서대로 모아 max_chars 를 넘기 직전까지 한 청크로 묶는다. (페이지 경계를 넘을 수 있음)
  4. 다음 청크는 이전 청크의 끝 overlap 글자(단어 경계로 정리)를 앞에 붙여 시작한다.
     → 청크 경계에서 문맥이 끊기는 것을 줄인다. 청크 길이는 최대 max_chars + overlap.
  5. 각 청크에 출처 파일명·시작/끝 페이지를 붙인다. (답변 근거 표시와 Chroma 메타데이터에 사용)

크기를 '글자 수'로 잡은 이유: 토크나이저에 의존하지 않아 임베딩 모델을 바꿔도 코드가 그대로이고,
한글은 대략 1~2글자 = 1토큰이라 800자 ≈ 400~600토큰으로 일반적인 임베딩 모델 입력 한도(512)에 근접한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf_loader import ParsedDocument

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
# 문장 끝(. ? ! 。) 뒤의 공백, 또는 줄바꿈에서 자른다
_SENTENCE_SPLIT = re.compile(r"(?<=[.?!。])\s+|\n")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page_start: int
    page_end: int
    index: int  # 문서 내 청크 순번 (0부터)

    def to_metadata(self) -> dict:
        """벡터DB(Chroma)에 텍스트와 함께 저장할 메타데이터 (4번 설계서 참고)."""
        return {
            "source": self.source,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chunk_index": self.index,
        }


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """max_chars 를 넘는 문단을 문장 단위로 쪼개 max_chars 이하 조각들로 만든다."""
    pieces: list[str] = []
    current = ""
    for sentence in (s.strip() for s in _SENTENCE_SPLIT.split(paragraph)):
        if not sentence:
            continue
        if len(sentence) > max_chars:  # 문장 하나가 너무 김 → 강제 분할
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_hard_split(sentence, max_chars))
            continue
        candidate = f"{current} {sentence}" if current else sentence
        if len(candidate) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _units(doc: ParsedDocument, max_chars: int) -> list[tuple[str, int]]:
    """문서를 (조각 텍스트, 페이지 번호) 목록으로 변환. 모든 조각은 max_chars 이하."""
    units: list[tuple[str, int]] = []
    for page in doc.pages:
        for paragraph in _PARAGRAPH_SPLIT.split(page.text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if len(paragraph) <= max_chars:
                units.append((paragraph, page.number))
            else:
                units.extend((p, page.number) for p in _split_long_paragraph(paragraph, max_chars))
    return units


def _overlap_tail(text: str, overlap: int) -> str:
    """청크 끝의 overlap 글자를 가져오되, 단어 중간에서 시작하지 않도록 첫 공백 뒤부터 사용."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    match = re.search(r"\s", tail)
    if match and match.end() < len(tail):
        tail = tail[match.end() :]
    return tail.strip()


def chunk_document(
    doc: ParsedDocument, max_chars: int = 800, overlap: int = 100
) -> list[Chunk]:
    if max_chars <= 0:
        raise ValueError("max_chars 는 1 이상이어야 합니다.")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap 은 0 이상, max_chars 미만이어야 합니다.")

    chunks: list[Chunk] = []
    parts: list[str] = []
    pages: list[int] = []
    length = 0

    def flush() -> None:
        nonlocal parts, pages, length
        text = "\n\n".join(parts).strip()
        if text:
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.name}::{idx}",
                    text=text,
                    source=doc.name,
                    page_start=min(pages),
                    page_end=max(pages),
                    index=idx,
                )
            )
        parts, pages, length = [], [], 0

    for text, page_no in _units(doc, max_chars):
        added = len(text) + (2 if parts else 0)  # 문단 구분자 "\n\n" 포함
        if parts and length + added > max_chars:
            tail = _overlap_tail("\n\n".join(parts), overlap)
            prev_end_page = max(pages)
            flush()
            if tail:  # 이전 청크 끝부분을 겹쳐서 다음 청크 시작
                parts, pages, length = [tail], [prev_end_page], len(tail)
            added = len(text) + (2 if parts else 0)
        parts.append(text)
        pages.append(page_no)
        length += added
    flush()
    return chunks
