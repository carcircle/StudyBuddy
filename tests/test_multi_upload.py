"""자료 관리: PDF 여러 개를 한 번에 올려 한꺼번에 저장. 저장할 수 없는 파일(암호·스캔본·같은 이름)은 건너뛴다."""
from pathlib import Path

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from studybuddy.embedder import Embedder
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder
from test_outline import make_pdf

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def pdf(word: str) -> bytes:
    return make_pdf([[(f"{word} heading", 12)]])


def locked_pdf() -> bytes:
    doc = pymupdf.open(stream=pdf("secret"), filetype="pdf")
    return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t = store.create("여러 개 선생님")
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    assert at.session_state["view"] == "setup"
    return at, t, store


def test_upload_several_files_and_save_all_at_once(env):
    at, t, store = env
    up = at.file_uploader(key=f"uploader_{t.id}")
    up.upload("a.pdf", pdf("alpha"), "application/pdf").upload("b.pdf", pdf("beta"), "application/pdf")
    up.upload("c.pdf", pdf("gamma"), "application/pdf").run()
    assert not at.exception
    assert len(at.metric) == 9  # 파일마다 (페이지·글자 수·조각 수)
    assert at.button(key="save_doc").label == "3개 모두 저장"

    at.button(key="save_doc").click().run()
    assert not at.exception
    assert any("자료 3개 저장 완료" in s.value for s in at.success)
    assert sorted(store.open(t.id).list_sources()) == ["a.pdf", "b.pdf", "c.pdf"]


def test_unsavable_files_are_skipped_and_explained(env):
    at, t, store = env
    up = at.file_uploader(key=f"uploader_{t.id}")
    up.upload("ok.pdf", pdf("alpha"), "application/pdf")
    up.upload("locked.pdf", locked_pdf(), "application/pdf")  # 비밀번호가 필요
    up.upload("ok.pdf", pdf("alpha2"), "application/pdf").run()  # 같은 이름
    assert not at.exception
    assert any("암호가 걸린 PDF" in i.value for i in at.info)
    assert any("같은 이름" in w.value for w in at.warning)
    assert at.button(key="save_doc").label == "이 선생님에게 저장"  # 저장 가능한 건 1개
    assert any("3개 중 1개만" in c.value for c in at.caption)

    at.button(key="save_doc").click().run()
    assert list(store.open(t.id).list_sources()) == ["ok.pdf"]
    assert any("'ok' 저장 완료" in s.value for s in at.success)  # 1개면 예전과 같은 문구(파일 이름 하나)


def test_no_save_button_until_something_is_ready(env):
    at, t, _ = env
    assert not [b for b in at.button if b.key == "save_doc"]
    at.file_uploader(key=f"uploader_{t.id}").upload("locked.pdf", locked_pdf(), "application/pdf").run()
    assert not [b for b in at.button if b.key == "save_doc"]  # 비밀번호 전에는 저장할 수 없다
