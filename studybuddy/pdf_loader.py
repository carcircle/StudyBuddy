"""PDF 텍스트 추출 (3번 문서 처리 - 파싱).

범위: 텍스트가 들어 있는 PDF만 지원한다. 스캔본/이미지 PDF(OCR)는 제외 범위이므로
텍스트가 없는 페이지는 `empty_pages` 로 알려주기만 한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF


class PDFParseError(Exception):
    """열 수 없는 PDF 등 파싱 자체가 불가능한 경우."""


class PasswordRequired(PDFParseError):
    """암호가 걸린 PDF인데 비밀번호가 주어지지 않음."""


class WrongPassword(PDFParseError):
    """주어진 비밀번호가 틀림."""


@dataclass
class Page:
    number: int  # 1부터 시작하는 실제 페이지 번호
    text: str


@dataclass
class ParsedDocument:
    name: str
    pages: list[Page] = field(default_factory=list)  # 텍스트가 있는 페이지만
    empty_pages: list[int] = field(default_factory=list)  # 텍스트가 없는 페이지 번호
    total_pages: int = 0

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def is_empty(self) -> bool:
        """추출된 텍스트가 전혀 없음 = 스캔본일 가능성이 큼."""
        return not self.pages


_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    """추출 텍스트의 잡음 제거: NUL 문자, 줄 끝 공백, 과도한 빈 줄."""
    text = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def is_password_protected(data: bytes) -> bool:
    """열 때 비밀번호가 필요한 PDF인지 확인. 열 수 없는 파일은 False (파싱 단계에서 오류로 처리)."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return bool(doc.needs_pass)
    except Exception:
        return False


def parse_pdf(data: bytes, name: str = "document.pdf", password: str = "") -> ParsedDocument:
    """PDF 바이트에서 페이지별 텍스트를 추출한다. 암호 PDF는 password 가 필요하다.

    비밀번호 기억은 materials.MaterialStore 가 맡는다(이 모듈은 저장하지 않는다).
    """
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # PyMuPDF 는 형식 오류 시 여러 예외 타입을 던진다
        raise PDFParseError(f"PDF를 열 수 없습니다: {e}") from e

    with doc:
        if doc.needs_pass:
            if not password:
                raise PasswordRequired("암호가 걸린 PDF입니다. 비밀번호를 입력하세요.")
            if not doc.authenticate(password):  # 실패하면 0
                raise WrongPassword("비밀번호가 올바르지 않습니다.")
        result = ParsedDocument(name=name, total_pages=doc.page_count)
        for index, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                result.pages.append(Page(number=index, text=text))
            else:
                result.empty_pages.append(index)
    return result


def parse_pdf_path(path: str | Path) -> ParsedDocument:
    path = Path(path)
    return parse_pdf(path.read_bytes(), name=path.name)
