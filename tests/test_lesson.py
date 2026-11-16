"""대화형 레슨: 교재 고르기, 완료 표시 처리, 저장, 시스템 프롬프트 교체, 화면 흐름(진행·오류·완료·새 레슨). Gemini 는 가짜."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy import lesson
from studybuddy.embedder import Embedder
from studybuddy.knowledge_base import Hit
from studybuddy.llm import SYSTEM_PROMPT, LLMError, TutorLLM
from studybuddy.materials import MaterialStore
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk
from test_outline import BOOK, make_pdf

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
LONG = "가" * 250


def hit(page, text=LONG):
    return Hit(text=text, source="a.pdf", page_start=page, page_end=page, distance=0.0)


# ------------------------------------------------------------------ 교재 고르기 · 완료 표시 · 저장
def test_pick_lesson_chunks_filters_pages_skips_short_and_caps():
    chunks = [hit(p) for p in range(1, 21)] + [hit(5, text="표지")]
    picked, truncated = lesson.pick_lesson_chunks(chunks, 3, 6)
    assert [c.page_start for c in picked] == [3, 4, 5, 6] and not truncated  # 짧은 조각은 빠진다
    picked, truncated = lesson.pick_lesson_chunks(chunks, 1, 20)
    assert len(picked) == lesson.MAX_LESSON_CHUNKS and truncated and picked[0].page_start == 1  # 앞에서부터 자른다
    assert lesson.pick_lesson_chunks(chunks, 30, 40) == ([], False)


def test_split_done_removes_marker():
    assert lesson.split_done("설명입니다.") == ("설명입니다.", False)
    assert lesson.split_done("정리\n\n[레슨 완료]") == ("정리", True)


def test_prompt_rules_and_new_lesson_state():
    for must in ["교재", "개념 하나", "질문을 정확히 1개", lesson.DONE_MARK, "그대로 되묻지 말고", "파일명은 쓰지 마"]:
        assert must in lesson.LESSON_SYSTEM
    state = lesson.new_lesson("teacher-0123abcd", "a.pdf", "제목", 2, 3, [hit(2), hit(3)])
    assert state["messages"] == [{"role": "user", "content": lesson.START_MESSAGE, "hidden": True}]
    ctx = lesson.context_of(state)
    assert ctx[0].startswith("(쪽: p.2)") and "a.pdf" not in ctx[0] and LONG in ctx[0] and not state["done"]  # 파일명 없이 쪽수만


def test_save_load_delete_and_corrupt(tmp_path):
    state = lesson.new_lesson("t1", "a.pdf", "제목", 1, 2, [hit(1)])
    lesson.save_lesson(tmp_path / "l", "t1", state)
    assert lesson.load_lesson(tmp_path / "l", "t1")["title"] == "제목"
    assert lesson.load_lesson(tmp_path / "l", "other") is None
    (tmp_path / "l" / "t1.json").write_text("{깨짐", encoding="utf-8")
    assert lesson.load_lesson(tmp_path / "l", "t1") is None
    lesson.save_lesson(tmp_path / "l", "t1", state)
    lesson.delete_lesson(tmp_path / "l", "t1")
    assert lesson.load_lesson(tmp_path / "l", "t1") is None


# ------------------------------------------------------------------ llm.stream_answer 의 system 교체
class Models:
    def __init__(self):
        self.config = None

    def generate_content_stream(self, model, contents, config):
        self.config = config
        return iter([SimpleNamespace(text="안녕")])


def test_stream_answer_uses_custom_system_only_when_given():
    models = Models()
    llm = TutorLLM("k", "m", client=SimpleNamespace(models=models))
    assert list(llm.stream_answer("q", system="레슨 규칙")) == ["안녕"]
    assert models.config.system_instruction == "레슨 규칙"
    list(llm.stream_answer("q"))
    assert models.config.system_instruction == SYSTEM_PROMPT  # 안 주면 예전과 똑같다


# ------------------------------------------------------------------ 화면 흐름
@pytest.fixture
def lenv(monkeypatch, tmp_path):
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))
    calls = []
    replies = ["첫 개념 설명입니다. 질문: A는?"]

    def fake_stream(self, question, history=(), context=None, system=None):
        calls.append({"question": question, "history": list(history), "context": context, "system": system})
        reply = replies.pop(0) if replies else "다음 설명. 질문?"
        if isinstance(reply, Exception):
            raise reply
        yield reply

    monkeypatch.setattr(TutorLLM, "stream_answer", fake_stream)
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t = store.create("레슨 선생님")
    store.open(t.id).add_document([chunk("n.pdf", i, "내용" * 400, i + 1) for i in range(8)])  # 조각 800자 → 두 쪽이면 레슨 최소 글자 수를 넘는다
    MaterialStore(tmp_path / "data" / "materials").save(t.id, "n.pdf", make_pdf(BOOK))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    at.button(key="open_lesson").click().run()
    return SimpleNamespace(at=at, teacher=t, calls=calls, replies=replies, dir=tmp_path)


def start_unit(env, name="Subject Two Advanced"):
    box = env.at.selectbox(key="lesson_unit_n.pdf")
    box.select_index(next(i for i, o in enumerate(box.options) if name in o)).run()
    env.at.button(key="lesson_start").click().run()


def test_lesson_flow_start_answer_finish_and_new(lenv):
    at = lenv.at
    assert at.session_state["view"] == "lesson" and not at.exception
    start_unit(lenv)
    assert not at.exception and len(lenv.calls) == 1
    first = lenv.calls[0]
    assert first["question"] == lesson.START_MESSAGE and first["system"] == lesson.LESSON_SYSTEM
    assert first["context"] and all(c.startswith("(쪽: p.") and "n.pdf" not in c for c in first["context"])
    pages = {int(c.split("p.")[1].split(")")[0].split("-")[0]) for c in first["context"]}
    assert pages <= {5, 6}  # 고른 단원(과목 2: 5~6쪽)의 조각만 교재
    assert "첫 개념 설명입니다" in " ".join(m.value for m in at.markdown)
    assert lesson.START_MESSAGE not in " ".join(m.value for m in at.markdown)  # 시작 신호는 화면에 안 보인다

    at.chat_input(key="lesson_input").set_value("A는 B예요").run()  # 내 답 → 선생님이 이어간다
    second = lenv.calls[1]
    assert second["question"] == "A는 B예요" and [m["role"] for m in second["history"]] == ["user", "assistant"]
    assert second["history"][0]["content"] == lesson.START_MESSAGE  # 이전 대화가 함께 간다

    lenv.replies.append("핵심 정리입니다.\n[레슨 완료]")
    at.chat_input(key="lesson_input").set_value("네").run()
    assert at.session_state["lesson"]["done"] and "[레슨 완료]" not in at.session_state["lesson"]["messages"][-1]["content"]
    assert any("레슨을 마쳤어요" in s.value for s in at.success)

    at.button(key="lesson_to_quiz").click().run()
    assert at.session_state["view"] == "quiz"
    at.button(key="view_home").click().run()
    assert any("끝낸 레슨" in m.value for m in at.markdown)  # 홈 카드에 저장된 레슨이 보인다
    at.button(key="open_lesson").click().run()
    at.button(key="lesson_new").click().run()  # 새 레슨: 단원 고르기로
    assert at.session_state["lesson"] is None and at.selectbox(key="lesson_unit_n.pdf").value is None


def test_lesson_is_restored_after_reopening(lenv):
    start_unit(lenv)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()  # 새 접속(앱을 다시 연 것과 같다)
    at.sidebar.button(key=f"pick_{lenv.teacher.id}").click().run()
    assert any("하던 레슨" in m.value for m in at.markdown)
    at.button(key="open_lesson").click().run()
    assert "첫 개념 설명입니다" in " ".join(m.value for m in at.markdown) and not at.exception


def test_lesson_error_shows_retry_without_losing_progress(lenv):
    lenv.replies[:] = [LLMError("요청 한도를 초과했습니다.")]
    start_unit(lenv)
    assert not at_exc(lenv) and any("요청 한도" in e.value for e in lenv.at.error)
    assert len(lenv.calls) == 1  # 오류 화면에서 자동으로 계속 호출하지 않는다
    lenv.replies.append("복구 후 설명")
    lenv.at.button(key="lesson_retry").click().run()
    assert any("복구 후 설명" in m.value for m in lenv.at.markdown) and len(lenv.calls) == 2


def at_exc(env):
    return bool(env.at.exception)


def test_lesson_without_outline_uses_page_range(lenv, tmp_path):
    MaterialStore(tmp_path / "data" / "materials").save(lenv.teacher.id, "n.pdf", make_pdf([[("제목없음", 10)]] * 3))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{lenv.teacher.id}").click().run()
    at.button(key="open_lesson").click().run()
    at.number_input(key="lesson_p1").set_value(2).run()
    at.number_input(key="lesson_p2").set_value(3).run()
    at.button(key="lesson_start").click().run()
    assert not at.exception and at.session_state["lesson"]["title"] == "p.2-3"
    assert {int(p["citation"].split("p.")[1].split("-")[0]) for p in at.session_state["lesson"]["passages"]} <= {2, 3}


def test_lesson_disabled_without_materials(lenv, tmp_path):
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    empty = store.create("자료 없는 선생님")
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{empty.id}").click().run()
    at.button(key="view_home").click().run()
    assert at.button(key="open_lesson").disabled


def test_lesson_needs_a_unit_choice_and_blocks_tiny_range(lenv, tmp_path):
    at = lenv.at
    assert at.selectbox(key="lesson_unit_n.pdf").value is None  # 기본은 '선택하세요'
    assert not [b for b in at.button if b.key == "lesson_start"]  # 고르기 전에는 시작 버튼이 없다
    assert lesson.enough_text([hit(1, "가" * 1500)]) and not lesson.enough_text([hit(1, "가" * 400)])

    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t2 = store.create("짧은 자료")
    store.open(t2.id).add_document([chunk("s.pdf", 0, "표제지 " * 40, 1)])  # 글이 적은 쪽(표제지처럼)
    MaterialStore(tmp_path / "data" / "materials").save(t2.id, "s.pdf", make_pdf([[("x", 10)]]))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{t2.id}").click().run()
    at.button(key="open_lesson").click().run()
    assert any("글이 너무 적어요" in w.value for w in at.warning)
    assert at.button(key="lesson_start").disabled


def test_trim_to_heading_drops_previous_unit_tail():
    chunks = [
        hit(22, "앞 단원 끝부분입니다. " * 20),
        hit(23, "더 앞 단원 내용 " * 10 + "Estimates   of\nLocation\n본문 시작입니다. " + "가" * 200),
        hit(24, "다음 쪽 본문 " * 30),
    ]
    from studybuddy import quiz

    out = quiz.trim_to_heading(chunks, "Estimates of Location")
    assert len(out) == 2 and out[0].text.startswith("Estimates   of\nLocation") and out[1] is chunks[2]  # 앞 조각·앞 글 제거
    assert "앞 단원" not in out[0].text and out[0].page_start == 23
    assert quiz.trim_to_heading(chunks, "없는 제목") == chunks  # 못 찾으면 그대로
    assert quiz.trim_to_heading(chunks, "Location Estimates") == chunks  # 단어 순서가 다르면 다른 제목
    picked, _ = lesson.pick_lesson_chunks(chunks, 22, 24, title="Estimates of Location")
    assert picked[0].text.startswith("Estimates") and len(picked) == 2
    assert len(lesson.pick_lesson_chunks(chunks, 22, 24)[0]) == 3  # 제목을 안 주면 쪽 범위만(예전 동작)


def test_lesson_uses_style_marks_finished_unit_and_shows_check_in_list(lenv):
    from studybuddy import style as stylelib

    at = lenv.at
    stylelib.save_style(lenv.dir / "data" / "teacher_settings", lenv.teacher.id, {"style": "friendly", "custom": ""})
    start_unit(lenv)
    assert lenv.calls[0]["system"] == lesson.LESSON_SYSTEM + stylelib.style_block({"style": "friendly"})  # 스타일은 레슨 규칙 뒤에
    assert at.get("download_button")  # 레슨 내보내기 버튼
    lenv.replies.append("핵심 정리입니다.\n[레슨 완료]")
    at.chat_input(key="lesson_input").set_value("네").run()
    assert not at.exception
    assert lesson.done_titles(lenv.dir / "data" / "lesson_progress", lenv.teacher.id, "n.pdf") == {"Subject Two Advanced"}

    at.button(key="lesson_new").click().run()  # 새 레슨 고르기: 끝낸 단원에 ✅
    box = at.selectbox(key="lesson_unit_n.pdf")
    assert any(o.startswith("✅") and "Subject Two Advanced" in o for o in box.options)
    assert not any(o.startswith("✅") and "Subject One" in o for o in box.options)
