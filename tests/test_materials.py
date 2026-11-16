"""근거 원문 보기: 원본 사본 보관과 쪽 그리기(형광펜) 테스트."""
import hashlib

import pymupdf
import pytest

from studybuddy.materials import MaterialStore, needs_password, page_count, render_pages
from studybuddy.pdf_loader import PasswordRequired, WrongPassword

TID = "teacher-0a1b2c3d"
LINES = ["트랜잭션은 하나의 논리적 작업 단위이다", "원자성은 모두 수행되거나 전혀 수행되지 않는 성질이다", "격리성은 서로 영향을 주지 않는 성질이다"]


def make_pdf(path, pages=2, password=None):
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page()
        y = 100
        for line in LINES:
            page.insert_text((72, y), f"{line} ({n + 1}쪽)" if n else line, fontname="korea", fontsize=12)
            y += 30
    if password:
        doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    else:
        doc.save(str(path))
    doc.close()


def test_store_save_path_delete_and_rejects_bad_names(tmp_path):
    ms = MaterialStore(tmp_path / "materials")
    ms.save(TID, "노트(1).pdf", b"%PDF-data")
    assert ms.path(TID, "노트(1).pdf").read_bytes() == b"%PDF-data"
    ms.save(TID, "노트(1).pdf", b"%PDF-new")  # 같은 이름 재저장 = 교체
    assert ms.path(TID, "노트(1).pdf").read_bytes() == b"%PDF-new"
    assert ms.path(TID, "없음.pdf") is None
    for bad in ["../x.pdf", "a/b.pdf", "", ".hidden"]:
        with pytest.raises(ValueError):
            ms.save(TID, bad, b"x")
        assert ms.path(TID, bad) is None
    with pytest.raises(ValueError):
        ms.save("../../etc", "a.pdf", b"x")
    ms.delete(TID, "노트(1).pdf")
    assert ms.path(TID, "노트(1).pdf") is None
    ms.save(TID, "a.pdf", b"x")
    ms.delete_teacher(TID)
    assert ms.path(TID, "a.pdf") is None


def test_render_pages_returns_png_with_highlights_and_limits_pages(tmp_path):
    pdf = tmp_path / "n.pdf"
    make_pdf(pdf, pages=5)
    before = hashlib.sha256(pdf.read_bytes()).hexdigest()
    pages = render_pages(pdf, 1, 5, highlight_text="\n".join(LINES))
    assert [p[0] for p in pages] == [1, 2, 3]  # 최대 3쪽
    assert pages[0][1].startswith(b"\x89PNG")
    assert pages[0][2] >= 3  # 1쪽의 세 줄 모두 찾아 칠함
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == before  # 원본 파일은 바뀌지 않음


def test_render_without_matching_text_marks_nothing_and_clamps_range(tmp_path):
    pdf = tmp_path / "n.pdf"
    make_pdf(pdf, pages=2)
    pages = render_pages(pdf, 2, 9, highlight_text="전혀 다른 문장입니다 아무데도 없음")
    assert [(p[0], p[2]) for p in pages] == [(2, 0)]


def test_encrypted_pdf_needs_password_and_is_stored_encrypted(tmp_path):
    pdf = tmp_path / "enc.pdf"
    make_pdf(pdf, pages=1, password="pw1234")
    ms = MaterialStore(tmp_path / "m")
    ms.save(TID, "enc.pdf", pdf.read_bytes())
    stored = ms.path(TID, "enc.pdf")
    assert needs_password(stored)  # 복호화한 사본을 만들지 않는다
    with pytest.raises(PasswordRequired):
        render_pages(stored, 1, 1)
    with pytest.raises(WrongPassword):
        render_pages(stored, 1, 1, password="틀림")
    pages = render_pages(stored, 1, 1, password="pw1234", highlight_text=LINES[0])
    assert pages[0][1].startswith(b"\x89PNG") and pages[0][2] >= 1


def test_password_is_remembered_on_disk_and_removed_with_doc_or_teacher(tmp_path):
    import json
    import stat

    store = MaterialStore(tmp_path / "materials")
    tid = "teacher-0123abcd"
    store.save(tid, "a.pdf", b"x")
    store.save(tid, "b.pdf", b"y")
    assert store.get_password(tid, "a.pdf") == ""

    store.save_password(tid, "a.pdf", "비번 1234")
    store.save_password(tid, "b.pdf", "pw2")
    # 새 객체(= 앱을 껐다 켠 것)에서도 읽힌다
    again = MaterialStore(tmp_path / "materials")
    assert again.get_password(tid, "a.pdf") == "비번 1234"
    assert again.get_password(tid, "b.pdf") == "pw2"

    pw_file = tmp_path / "materials" / tid / ".passwords.json"
    assert stat.S_IMODE(pw_file.stat().st_mode) == 0o600  # 나만 읽고 쓰기
    assert json.loads(pw_file.read_text(encoding="utf-8"))["a.pdf"] == "비번 1234"

    store.delete(tid, "a.pdf")  # 자료를 지우면 비밀번호도 같이
    assert store.get_password(tid, "a.pdf") == ""
    assert store.get_password(tid, "b.pdf") == "pw2"
    store.forget_password(tid, "b.pdf")
    assert not pw_file.exists()  # 마지막 항목이 지워지면 파일도 없어짐

    store.save_password(tid, "b.pdf", "pw3")
    store.delete_teacher(tid)  # 선생님을 지우면 통째로
    assert store.get_password(tid, "b.pdf") == ""


def test_password_store_rejects_bad_names_and_survives_broken_file(tmp_path):
    store = MaterialStore(tmp_path / "materials")
    tid = "teacher-0123abcd"
    with pytest.raises(ValueError):
        store.save_password(tid, "../evil.pdf", "x")
    with pytest.raises(ValueError):
        store.save_password("not-a-teacher", "a.pdf", "x")
    assert store.get_password(tid, ".passwords.json") == ""
    d = tmp_path / "materials" / tid
    d.mkdir(parents=True)
    (d / ".passwords.json").write_text("{깨진 파일", encoding="utf-8")
    assert store.get_password(tid, "a.pdf") == ""
    store.save_password(tid, "a.pdf", "ok")  # 깨진 파일은 새로 덮어쓴다
    assert store.get_password(tid, "a.pdf") == "ok"


def test_page_count_plain_and_encrypted(tmp_path):
    plain = tmp_path / "p.pdf"
    make_pdf(plain, pages=3)
    assert page_count(plain) == 3
    locked = tmp_path / "l.pdf"
    make_pdf(locked, pages=2, password="pw1234")
    with pytest.raises(PasswordRequired):
        page_count(locked)
    with pytest.raises(WrongPassword):
        page_count(locked, "틀림")
    assert page_count(locked, "pw1234") == 2
