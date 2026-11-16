"""사용성 기능: 굵게 표시 보정, 대화 이름 바꾸기·검색·제목 요약, 다시 생성·질문 수정·평가, 답변 중단, PDF 끌어다 놓기."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy.embedder import Embedder
from studybuddy.llm import LLMError, TutorLLM
from studybuddy.markdown_fix import HAIR, fix_markdown
from studybuddy.sessions import ChatStore
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


# ------------------------------------------------------------------ 굵게 보정
def test_fix_markdown_adds_hair_space_only_where_commonmark_fails():
    assert fix_markdown("선택된 **주 키(Main Key)**입니다") == f"선택된 **주 키(Main Key)**{HAIR}입니다"
    assert fix_markdown("글자**(괄호)** 뒤") == f"글자{HAIR}**(괄호)** 뒤"
    ok = "이미 **정상** 입니다 (**괄호 앞**)"
    assert fix_markdown(ok) == ok  # 멀쩡한 건 그대로
    assert fix_markdown("별표 없음") == "별표 없음"


def test_fix_markdown_leaves_code_untouched():
    code = "```sql\nSELECT **a(b)**c\n```\n`**x(y)**z`"
    assert fix_markdown(code) == code


# ------------------------------------------------------------------ 저장소: 이름 바꾸기 · 검색
def test_rename_keeps_recency_and_ignores_blank(tmp_path):
    store = ChatStore(tmp_path)
    a = store.new_session("첫째 질문")
    a.messages = [{"role": "user", "content": "x"}]
    store.save("general", a)
    b = store.new_session("둘째 질문")
    store.save("general", b)
    assert [s.id for s in store.list("general")] == [b.id, a.id]
    before = store.load("general", a.id).updated_at
    assert store.rename("general", a.id, "  새   이름 ")
    after = store.load("general", a.id)
    assert after.title == "새 이름" and after.updated_at == before and after.messages == a.messages
    assert [s.id for s in store.list("general")] == [b.id, a.id]  # 이름만 바꿨으니 순서는 그대로
    assert not store.rename("general", a.id, "   ")
    assert not store.rename("general", "0" * 12, "없는 대화")


def test_search_matches_title_and_content_case_insensitively(tmp_path):
    store = ChatStore(tmp_path)
    s1 = store.new_session("정규화란")
    s1.messages = [{"role": "assistant", "content": "제1정규형은 원자값만 허용합니다"}]
    s2 = store.new_session("인덱스")
    s2.messages = [{"role": "assistant", "content": "B-Tree 구조를 씁니다"}]
    store.save("general", s1)
    store.save("general", s2)
    by_title = store.search("general", "정규화")
    assert [s.id for s, _ in by_title] == [s1.id] and by_title[0][1] == ""
    by_body = store.search("general", "b-tree")
    assert [s.id for s, _ in by_body] == [s2.id] and "B-Tree" in by_body[0][1]
    assert store.search("general", "없는말") == [] and store.search("general", "  ") == []


# ------------------------------------------------------------------ 제목 요약
class TitleModels:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.prompt = text, error, None

    def generate_content(self, model, contents, config):
        self.prompt = contents
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def test_suggest_title_cleans_and_limits_output():
    models = TitleModels(text='  "기본키와 후보키의 차이."\n')
    llm = TutorLLM("k", "m", client=SimpleNamespace(models=models))
    assert llm.suggest_title("기본키가 뭐야", "설명...") == "기본키와 후보키의 차이"
    assert "[질문]" in models.prompt and "기본키가 뭐야" in models.prompt
    long = TutorLLM("k", "m", client=SimpleNamespace(models=TitleModels(text="가" * 40)))
    assert len(long.suggest_title("q", "a")) <= 25


def test_suggest_title_errors_become_llm_error():
    llm = TutorLLM("k", "m", client=SimpleNamespace(models=TitleModels(error=TimeoutError("slow"))))
    with pytest.raises(LLMError):
        llm.suggest_title("q", "a")
    empty = TutorLLM("k", "m", client=SimpleNamespace(models=TitleModels(text="  ")))
    with pytest.raises(LLMError):
        empty.suggest_title("q", "a")


# ------------------------------------------------------------------ 화면 흐름
@pytest.fixture
def env(monkeypatch, tmp_path):
    log = []
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))

    def fake_stream(self, question, history=(), context=None):
        log.append({"q": question, "history": list(history)})
        return iter([f"답{len(log)}:{question}"])

    monkeypatch.setattr(TutorLLM, "stream_answer", fake_stream)
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t = store.create("DB 선생님")
    store.open(t.id).add_document([chunk("db.pdf", 0, "트랜잭션은 ACID 성질을 만족해야 한다", 3)])
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    return SimpleNamespace(at=at, log=log, teacher=t, chats=ChatStore(tmp_path / "data" / "chats"))


def test_messages_get_timestamps(env):
    env.at.chat_input[0].set_value("트랜잭션 ACID").run()
    msgs = env.at.session_state["messages"]
    assert all(m.get("ts") for m in msgs)


def test_regenerate_replaces_last_answer_with_same_question(env):
    at = env.at
    at.chat_input[0].set_value("트랜잭션 ACID").run()
    at.button(key="regen_1").click().run()
    assert not at.exception
    msgs = at.session_state["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]  # 쌍이 늘지 않고 바뀐다
    assert msgs[1]["content"] == "답2:트랜잭션 ACID" and env.log[1]["history"] == []
    assert not [b for b in at.button if b.key == "regen_0"]  # 다시 생성은 마지막 답에만


def test_edit_question_restarts_from_that_point(env):
    at = env.at
    at.chat_input[0].set_value("처음 질문").run()
    at.chat_input[0].set_value("둘째 질문").run()
    at.button(key="editmsg_2").click().run()  # 둘째 질문 수정
    assert at.session_state["edit_idx"] == 2
    at.text_area(key="edit_text_2").set_value("고친 둘째 질문").run()
    at.button(key="edit_send_2").click().run()
    assert not at.exception
    contents = [m["content"] for m in at.session_state["messages"]]
    assert contents[:2] == ["처음 질문", "답1:처음 질문"] and contents[2] == "고친 둘째 질문"
    assert len(contents) == 4 and at.session_state["edit_idx"] is None
    assert [m["role"] for m in env.log[-1]["history"]] == ["user", "assistant"]  # 앞 대화는 맥락으로 유지


def test_edit_cancel_changes_nothing(env):
    at = env.at
    at.chat_input[0].set_value("질문").run()
    at.button(key="editmsg_0").click().run()
    at.button(key="edit_cancel_0").click().run()
    assert at.session_state["edit_idx"] is None
    assert [m["content"] for m in at.session_state["messages"]][0] == "질문"


def test_feedback_toggles_and_is_saved(env):
    at = env.at
    at.chat_input[0].set_value("질문").run()
    sid = at.session_state["session_id"]
    at.button(key="fb_up_1").click().run()
    assert at.session_state["messages"][1]["fb"] == "up"
    assert env.chats.load(env.teacher.id, sid).messages[1]["fb"] == "up"
    at.button(key="fb_down_1").click().run()  # 다른 쪽을 누르면 바뀐다
    assert at.session_state["messages"][1]["fb"] == "down"
    at.button(key="fb_down_1").click().run()  # 같은 쪽을 다시 누르면 해제
    assert "fb" not in at.session_state["messages"][1]


def test_interrupted_answer_keeps_partial_text(env):
    at = env.at
    at.chat_input[0].set_value("첫 질문").run()
    # 답변 도중 끊긴 상황을 흉내: 이전 실행이 남긴 inflight 가 다음 실행 맨 앞에서 대화에 반영된다
    at.session_state["inflight"] = {"q": "끊긴 질문", "partial": "여기까지 받음", "citations": []}
    at.run()
    msgs = at.session_state["messages"]
    assert msgs[-2]["content"] == "끊긴 질문"
    assert msgs[-1]["content"].startswith("여기까지 받음") and "중단" in msgs[-1]["content"]
    assert "inflight" not in at.session_state
    saved = env.chats.load(env.teacher.id, at.session_state["session_id"])
    assert len(saved.messages) == 4


def test_interrupted_with_nothing_received_still_records_question(env):
    at = env.at
    at.session_state["inflight"] = {"q": "아무것도 못 받음", "partial": "", "citations": []}
    at.run()
    assert at.session_state["messages"][0]["content"] == "아무것도 못 받음"
    assert "중단" in at.session_state["messages"][1]["content"]


def test_new_session_gets_generated_title_and_rename_works(env, monkeypatch):
    at = env.at
    monkeypatch.setattr(TutorLLM, "suggest_title", lambda self, q, a: "ACID 성질 정리")
    at.chat_input[0].set_value("트랜잭션 ACID 성질이 뭐야?").run()
    assert at.session_state["session_title"] == "ACID 성질 정리"
    sid = at.session_state["session_id"]
    assert env.chats.load(env.teacher.id, sid).title == "ACID 성질 정리"
    # 두 번째 질문은 제목을 다시 만들지 않는다
    monkeypatch.setattr(TutorLLM, "suggest_title", lambda self, q, a: "바뀌면 안 됨")
    at.chat_input[0].set_value("더 설명해줘").run()
    assert at.session_state["session_title"] == "ACID 성질 정리"
    # 이름 바꾸기
    at.text_input(key=f"rename_{sid}").set_value("내가 붙인 이름").run()
    at.button(key="rename_save").click().run()
    assert at.session_state["session_title"] == "내가 붙인 이름"
    assert env.chats.load(env.teacher.id, sid).title == "내가 붙인 이름"


def test_title_failure_falls_back_to_first_question(env):
    env.at.chat_input[0].set_value("트랜잭션 ACID 성질이 뭐야?").run()  # conftest 가 제목 요약을 실패시킨다
    assert env.at.session_state["session_title"] == "트랜잭션 ACID 성질이 뭐야?"


def test_sidebar_search_finds_by_content_and_opens_session(env):
    at = env.at
    at.chat_input[0].set_value("트랜잭션 ACID").run()
    sid = at.session_state["session_id"]
    at.sidebar.button(key="new_" + env.teacher.id).click().run()  # 다른 화면으로 이동
    assert at.session_state["session_id"] is None
    at.sidebar.text_input(key="sidebar_search").set_value("답1").run()  # 답변 내용으로 검색
    found = [b for b in at.sidebar.button if b.key == f"found_{sid}"]
    assert found, "검색 결과 버튼이 있어야 한다"
    found[0].click().run()
    assert at.session_state["session_id"] == sid and at.session_state["view"] == "chat"
    assert at.sidebar.text_input(key="sidebar_search").value == ""  # 이동 후 검색창은 비워진다


def test_sidebar_search_without_match(env):
    env.at.sidebar.text_input(key="sidebar_search").set_value("전혀없는단어").run()
    assert "검색 결과가 없어요" in " ".join(c.value for c in env.at.sidebar.caption)


# ------------------------------------------------------------------ 채팅창에 PDF 끌어다 놓기
def _make_pdf(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), text, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def _drop_files(monkeypatch, files, text=""):
    """AppTest 는 파일 첨부를 못 보내므로, 입력창이 '파일이 붙은 값'을 한 번 돌려주는 것처럼 바꾼다."""
    import streamlit as st

    real = st.chat_input
    sent = {"done": False}

    def fake(*args, **kwargs):
        if kwargs.get("key") == "chat_input" and not sent["done"]:
            assert kwargs.get("accept_file") == "multiple"  # 선생님 대화창은 파일을 받는다
            sent["done"] = True
            return {"text": text, "files": files}
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "chat_input", fake)


def _pdf_file(name, text):
    data = _make_pdf(text)
    return SimpleNamespace(name=name, getvalue=lambda: data)


def test_dropping_pdf_in_chat_saves_it_to_the_teacher(env, monkeypatch):
    _drop_files(monkeypatch, [_pdf_file("새자료.pdf", "Normalization removes redundancy.")])
    env.at.session_state["view"] = "chat"  # 선생님 홈의 입력창이 아니라 대화 화면의 입력창
    at = env.at.run()
    assert not at.exception
    store = TeacherStore(Path(at.session_state["teacher_id"] and env.chats.root.parent / "chroma"), FakeEmbedder())
    sources = store.open(env.teacher.id).list_sources()
    assert "새자료.pdf" in sources and sources["새자료.pdf"] >= 1
    assert "db.pdf" in sources  # 기존 자료는 그대로
    assert any("새자료" in t.value and "저장 완료" in t.value for t in at.toast)
    assert at.session_state["messages"] == []  # 파일만 올렸으니 대화는 생기지 않는다


def test_dropping_pdf_with_question_saves_then_answers(env, monkeypatch):
    _drop_files(monkeypatch, [_pdf_file("합본.pdf", "Indexes speed up search.")], text="인덱스가 뭐야?")
    env.at.session_state["view"] = "chat"
    at = env.at.run()
    assert not at.exception
    assert [m["content"] for m in at.session_state["messages"]][0] == "인덱스가 뭐야?"
    assert env.log and env.log[0]["q"] == "인덱스가 뭐야?"


def test_dropping_broken_pdf_shows_message_instead_of_crashing(env, monkeypatch):
    bad = SimpleNamespace(name="깨짐.pdf", getvalue=lambda: b"not a pdf")
    _drop_files(monkeypatch, [bad])
    env.at.session_state["view"] = "chat"
    at = env.at.run()
    assert not at.exception
    assert any("깨짐" in t.value for t in at.toast)
