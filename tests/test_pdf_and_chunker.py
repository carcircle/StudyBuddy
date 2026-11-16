import pymupdf
import pytest

from studybuddy.chunker import chunk_document
from studybuddy.pdf_loader import (
    Page,
    PasswordRequired,
    PDFParseError,
    ParsedDocument,
    WrongPassword,
    clean_text,
    is_password_protected,
    parse_pdf,
)


def make_pdf(pages: list[str]) -> bytes:
    """테스트용 PDF 생성. 빈 문자열이면 텍스트 없는 페이지."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 100), text, fontname="korea", fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def make_doc(*page_texts: str) -> ParsedDocument:
    pages = [Page(number=i, text=t) for i, t in enumerate(page_texts, start=1) if t]
    return ParsedDocument(name="t.pdf", pages=pages, total_pages=len(page_texts))


# ------------------------------------------------------------------ 파싱
def test_clean_text_removes_noise():
    raw = "a  \r\nb\x00\n\n\n\n\nc   \n"
    assert clean_text(raw) == "a\nb\n\nc"


def test_parse_pdf_extracts_korean_and_marks_empty_pages():
    data = make_pdf(["정규화는 중복을 줄이는 과정이다", "", "SQL 기본 문법"])
    doc = parse_pdf(data, "note.pdf")
    assert doc.total_pages == 3
    assert [p.number for p in doc.pages] == [1, 3]
    assert doc.empty_pages == [2]
    assert "정규화" in doc.pages[0].text
    assert not doc.is_empty


def test_parse_pdf_scanned_like_is_empty():
    doc = parse_pdf(make_pdf(["", ""]), "scan.pdf")
    assert doc.is_empty and doc.empty_pages == [1, 2]


def test_parse_pdf_invalid_bytes_raises():
    with pytest.raises(PDFParseError):
        parse_pdf(b"not a pdf at all", "bad.pdf")


# ------------------------------------------------------------------ 암호 PDF
def make_encrypted_pdf(text: str, user_pw: str) -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), text, fontname="korea", fontsize=12)
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=user_pw, owner_pw=user_pw + "-owner"
    )
    doc.close()
    return data


def test_encrypted_pdf_needs_password():
    data = make_encrypted_pdf("비밀 문서 내용", "1234")
    assert is_password_protected(data)
    assert not is_password_protected(make_pdf(["일반 문서"]))
    with pytest.raises(PasswordRequired):
        parse_pdf(data, "secret.pdf")


def test_encrypted_pdf_wrong_password():
    data = make_encrypted_pdf("비밀 문서 내용", "1234")
    with pytest.raises(WrongPassword):
        parse_pdf(data, "secret.pdf", password="9999")


def test_encrypted_pdf_correct_password_extracts_text():
    data = make_encrypted_pdf("비밀 문서 내용", "1234")
    doc = parse_pdf(data, "secret.pdf", password="1234")
    assert "비밀 문서" in doc.pages[0].text


def test_password_errors_are_parse_errors():
    assert issubclass(PasswordRequired, PDFParseError) and issubclass(WrongPassword, PDFParseError)


def test_is_password_protected_false_for_garbage():
    assert is_password_protected(b"not a pdf") is False


# ------------------------------------------------------------------ 청킹
def test_short_document_is_single_chunk_with_page_range():
    doc = make_doc("첫 문단입니다.", "둘째 페이지 문단입니다.")
    chunks = chunk_document(doc, max_chars=800, overlap=100)
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)
    assert chunks[0].id == "t.pdf::0"


def test_chunks_respect_size_limit_and_keep_all_text():
    sentence = "정규화는 데이터 중복을 최소화하는 설계 과정이다. "
    doc = make_doc(sentence * 100)  # 한 문단이 매우 김
    chunks = chunk_document(doc, max_chars=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 + 50 + 2 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_end_of_previous_chunk():
    paragraphs = "\n\n".join(f"문단{i} " + "가나다라마바사 " * 20 for i in range(6))
    chunks = chunk_document(make_doc(paragraphs), max_chars=300, overlap=60)
    assert len(chunks) >= 2
    for prev, nxt in zip(chunks, chunks[1:]):
        tail_word = prev.text.split()[-1]
        assert tail_word in nxt.text[:100]


def test_no_overlap_option():
    paragraphs = "\n\n".join(f"문단{i} " + "가나다라마바사 " * 20 for i in range(6))
    chunks = chunk_document(make_doc(paragraphs), max_chars=300, overlap=0)
    assert all(len(c.text) <= 300 for c in chunks)


def test_very_long_word_is_hard_split():
    chunks = chunk_document(make_doc("가" * 2000), max_chars=500, overlap=0)
    assert len(chunks) == 4 and all(len(c.text) <= 500 for c in chunks)


def test_page_numbers_across_pages():
    page1 = "\n\n".join(f"1페이지 문단{i} " + "가나다 " * 30 for i in range(3))
    page2 = "\n\n".join(f"2페이지 문단{i} " + "가나다 " * 30 for i in range(3))
    chunks = chunk_document(make_doc(page1, page2), max_chars=300, overlap=0)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    assert all(c.page_start <= c.page_end for c in chunks)


def test_metadata_fields():
    chunk = chunk_document(make_doc("내용"))[0]
    assert chunk.to_metadata() == {
        "source": "t.pdf", "page_start": 1, "page_end": 1, "chunk_index": 0
    }


def test_empty_document_has_no_chunks():
    assert chunk_document(ParsedDocument(name="e.pdf")) == []


@pytest.mark.parametrize("max_chars,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_document(make_doc("내용"), max_chars, overlap)
