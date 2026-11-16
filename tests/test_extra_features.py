"""2026-11-12 추가 기능: 설명 스타일, 퀴즈 난이도·병렬 생성·점수 기록·틀린 문제만 다시, 레슨 끝낸 단원, 내보내기. Gemini 는 가짜."""
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy import export, lesson, quiz, style
from studybuddy.embedder import Embedder
from studybuddy.knowledge_base import Hit
from studybuddy.llm import RAG_RULES, SYSTEM_PROMPT, LLMError, TutorLLM, chat_system
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
LONG = "가" * 250


def hit(i):
    return Hit(text=f"{LONG}{i}", source="a.pdf", page_start=i, page_end=i, distance=0.0)


def good(tag):
    return {"question": f"문제 {tag}?", "choices": ["가", "나", "다", "라"], "answer_index": 0, "explanation": "해설"}


# ------------------------------------------------------------------ 설명 스타일
def test_default_style_adds_nothing_and_unknown_values_fall_back():
    assert style.style_block(None) == "" and style.style_block({"style": "default", "custom": ""}) == ""
    assert style.normalize({"style": "없는스타일", "custom": 5}) == {"style": "default", "custom": "5"}
    assert style.normalize("엉뚱") == {"style": "default", "custom": ""}


def test_style_block_has_style_custom_and_guard_and_cleans_custom():
    block = style.style_block({"style": "concise", "custom": "예시를\n꼭   넣어 줘" + "x" * 300})
    assert "3줄" in block and "예시를 꼭 넣어 줘" in block and "\n예시" not in block
    assert "무시해" in block  # 스타일이 기본 규칙(자료만 사용·출처)을 못 바꾸게 못 박는다
    assert len(style.clean_custom("가" * 500)) == style.MAX_CUSTOM_LEN
    assert style.style_label({"style": "friendly", "custom": "z"}) == "친절하게 + 직접 입력" and style.style_label(None) == "기본"


def test_style_is_saved_per_teacher_and_corrupt_file_gives_default(tmp_path):
    style.save_style(tmp_path, "t1", {"style": "exam", "custom": "표로"})
    assert style.load_style(tmp_path, "t1") == {"style": "exam", "custom": "표로"}
    assert style.load_style(tmp_path, "t2") == style.normalize(None)
    (tmp_path / "t3.json").write_text("{깨짐", encoding="utf-8")
    assert style.load_style(tmp_path, "t3") == style.normalize(None)
    style.delete_style(tmp_path, "t1")
    assert style.load_style(tmp_path, "t1") == style.normalize(None)


def test_chat_system_adds_rag_rules_only_with_context_and_style_last():
    assert chat_system(False) == SYSTEM_PROMPT and chat_system(True) == SYSTEM_PROMPT + RAG_RULES
    s = chat_system(True, {"style": "friendly", "custom": ""})
    assert s.startswith(SYSTEM_PROMPT + RAG_RULES) and s.endswith(style.style_block({"style": "friendly"}))


# ------------------------------------------------------------------ 퀴즈 난이도
def test_quiz_system_adds_difficulty_and_style_only_when_chosen():
    assert quiz.quiz_system() == quiz.SYSTEM_PROMPT == quiz.quiz_system("normal") == quiz.quiz_system("없는값")
    assert "난이도: 쉬움" in quiz.quiz_system("easy") and "난이도: 어려움" in quiz.quiz_system("hard", "\n\n[설명 스타일]\n- x")
    assert quiz.quiz_system("hard", "\n\n[설명 스타일]\n- x").endswith("- x")


# ------------------------------------------------------------------ 병렬 생성
class SlowLLM:
    """청크 번호가 클수록 먼저 끝나게(= 끝나는 순서가 제출 순서와 반대) 만들어 순서 보장을 확인한다. 동시에 실행된 최대 개수도 센다."""

    def __init__(self, n, fail_on=None):
        self.n, self.fail_on, self.lock = n, fail_on, threading.Lock()
        self.running = self.peak = 0
        self.systems = []

    def generate_json(self, prompt, system=None, schema=None):
        idx = int(prompt.split("가" * 250)[1][:2].strip() or 0) if "가" * 250 in prompt else 0
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
            self.systems.append(system)
        try:
            time.sleep(0.02 * (self.n - idx))
            if self.fail_on == idx:
                raise LLMError("한도 초과")
            return good(idx)
        finally:
            with self.lock:
                self.running -= 1


def test_parallel_generation_keeps_passage_order_and_reports_progress_in_caller_thread():
    llm, seen, threads = SlowLLM(6), [], set()
    qs, errors = quiz.generate_quiz(
        [hit(i) for i in range(6)], llm, random.Random(0), on_progress=lambda d, t: (seen.append((d, t)), threads.add(threading.get_ident())),
        system="내 시스템", workers=3,
    )
    assert [q.question for q in qs] == [f"문제 {i}?" for i in range(6)] and errors == []
    assert seen == [(k, 6) for k in range(1, 7)] and threads == {threading.get_ident()}
    assert 1 < llm.peak <= 3  # 실제로 동시에 돌았고 한도를 넘지 않았다
    assert set(llm.systems) == {"내 시스템"}


def test_parallel_generation_stops_after_api_error_and_keeps_finished_questions():
    llm = SlowLLM(8, fail_on=7)  # 청크 7 이 가장 먼저 끝나며 실패
    qs, errors = quiz.generate_quiz([hit(i) for i in range(8)], llm, workers=2)
    assert errors == ["한도 초과"] and len(qs) < 8
    assert all(q.question.startswith("문제") for q in qs)


def test_generate_quiz_with_no_passages_returns_nothing():
    assert quiz.generate_quiz([], SlowLLM(0), workers=4) == ([], [])


# ------------------------------------------------------------------ 점수 기록 · 틀린 문제만
def test_history_is_saved_capped_and_ignores_garbage(tmp_path):
    assert quiz.load_history(tmp_path, "t") == []
    res = quiz.Result(score=3, total=5, correct=(True,) * 3 + (False,) * 2)
    quiz.add_history(tmp_path, "t", res, "hard", "범위", retry=True)
    e = quiz.load_history(tmp_path, "t")[0]
    assert (e["score"], e["total"], e["difficulty"], e["scope"], e["retry"]) == (3, 5, "hard", "범위", True)
    for _ in range(40):
        quiz.add_history(tmp_path, "t", res, "없는난이도", "x")
    entries = quiz.load_history(tmp_path, "t")
    assert len(entries) == quiz.MAX_HISTORY and entries[-1]["difficulty"] == "normal"
    (tmp_path / "bad.json").write_text('[1, {"score": "a"}, {"score": 1, "total": 2}]', encoding="utf-8")
    assert quiz.load_history(tmp_path, "bad") == [{"score": 1, "total": 2}]
    quiz.delete_history(tmp_path, "t")
    assert quiz.load_history(tmp_path, "t") == []


def test_wrong_only_keeps_wrong_and_unanswered_questions_only():
    qs = [{"question": f"q{i}", "answer_index": 0} for i in range(4)]
    state = {"teacher": "t", "questions": qs, "round": 2, "submitted": True, "selected": [0, 1, None, 0], "draft": [0],
             "skipped": 1, "difficulty": "hard", "scope": "s"}
    new = quiz.wrong_only(state)
    assert [q["question"] for q in new["questions"]] == ["q1", "q2"]
    assert new["round"] == 3 and new["submitted"] is False and new["selected"] == [] and new["draft"] == []
    assert new["retry"] is True and new["difficulty"] == "hard" and new["scope"] == "s" and new["skipped"] == 0
    assert quiz.wrong_only({**state, "selected": [0, 0, 0, 0]}) is None  # 다 맞혔으면 없음
    assert quiz.wrong_only({**state, "submitted": False}) is None


# ------------------------------------------------------------------ 레슨 끝낸 단원 · 내보내기
def test_lesson_progress_marks_once_per_unit_and_source(tmp_path):
    assert lesson.done_titles(tmp_path, "t", "a.pdf") == set()
    assert lesson.mark_done(tmp_path, "t", "a.pdf", "1장") is True
    assert lesson.mark_done(tmp_path, "t", "a.pdf", "1장") is False
    lesson.mark_done(tmp_path, "t", "b.pdf", "1장")
    assert lesson.done_titles(tmp_path, "t", "a.pdf") == {"1장"} and len(lesson.load_progress(tmp_path, "t")) == 2
    (tmp_path / "x.json").write_text("깨짐", encoding="utf-8")
    assert lesson.load_progress(tmp_path, "x") == []
    lesson.delete_progress(tmp_path, "t")
    assert lesson.load_progress(tmp_path, "t") == []


def test_export_markdown_for_chat_and_lesson_and_safe_filename():
    md = export.chat_markdown("SQLD", "NULL 정렬", [
        {"role": "user", "content": "NULL 정렬은?"},
        {"role": "assistant", "content": "Oracle은 최댓값", "citations": [{"citation": "a.pdf p.23-24", "text": "본문"}]},
    ])
    assert md.startswith("# NULL 정렬") and "선생님: SQLD" in md and "NULL 정렬은?" in md and "- a.pdf p.23-24" in md
    assert "본문" not in md  # 근거 원문 전체는 넣지 않고 출처만
    lmd = export.lesson_markdown({"title": "1장", "source": "a.pdf", "page_start": 3, "page_end": 8, "done": True, "messages": [
        {"role": "user", "content": lesson.START_MESSAGE, "hidden": True}, {"role": "assistant", "content": "설명"}]}, "SQLD")
    assert lesson.START_MESSAGE not in lmd and "설명" in lmd and "레슨 완료" in lmd and "p.3-8" in lmd
    assert export.safe_filename('a/b:c*?"<>|d') == "a b c d" and export.safe_filename("  ...  ") == "내보내기"
    assert len(export.safe_filename("가" * 100)) == 40


# ------------------------------------------------------------------ 화면 흐름
@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))
    log = SimpleNamespace(json_systems=[], stream_calls=[])
    counter = {"n": 0}
    lock = threading.Lock()

    def fake_json(self, prompt, system=None, schema=None):
        with lock:
            counter["n"] += 1
            n = counter["n"]
            log.json_systems.append(system)
        return {"question": f"문제 {n}?", "choices": ["가", "나", "다", "라"], "answer_index": 0, "explanation": "해설입니다"}

    def fake_stream(self, question, history=(), context=None, system=None):
        log.stream_calls.append({"system": system, "context": context})
        return iter(["답변입니다"])

    monkeypatch.setattr(TutorLLM, "generate_json", fake_json)
    monkeypatch.setattr(TutorLLM, "stream_answer", fake_stream)
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t = store.create("기능 선생님")
    store.open(t.id).add_document([chunk("n.pdf", i, "내용" * 150, i + 1) for i in range(8)])
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    return SimpleNamespace(at=at, teacher=t, log=log, dir=tmp_path, counter=counter)


def test_style_card_saves_choice_and_it_reaches_answer_prompt(env):
    at = env.at
    assert not at.exception and at.session_state["view"] == "home"
    at.selectbox(key=f"style_pick_{env.teacher.id}").set_value("concise").run()
    at.text_input(key=f"style_custom_{env.teacher.id}").set_value("표로 정리해 줘").run()
    saved = style.load_style(env.dir / "data" / "teacher_settings", env.teacher.id)
    assert saved == {"style": "concise", "custom": "표로 정리해 줘"}

    at.chat_input(key="home_input").set_value("정규화가 뭐야?").run()
    assert not at.exception
    sent = env.log.stream_calls[-1]
    assert sent["system"] and "3줄" in sent["system"] and "표로 정리해 줘" in sent["system"]
    assert sent["system"].startswith(SYSTEM_PROMPT + RAG_RULES)  # 자료 규칙은 그대로, 스타일은 끝에


def test_default_style_keeps_old_call_without_system(env):
    env.at.chat_input(key="home_input").set_value("정규화가 뭐야?").run()
    assert not env.at.exception and env.log.stream_calls[-1]["system"] is None


def test_quiz_difficulty_style_history_and_wrong_only_flow(env):
    at = env.at
    at.selectbox(key=f"style_pick_{env.teacher.id}").set_value("friendly").run()
    at.button(key="open_quiz").click().run()
    at.number_input(key="quiz_n").set_value(4).run()
    at.selectbox(key="quiz_difficulty").set_value("hard").run()
    at.button(key="quiz_make").click().run()
    assert not at.exception and env.counter["n"] == 4
    assert all("난이도: 어려움" in s and "격려" in s for s in env.log.json_systems)  # 난이도와 스타일 문구가 모두 간다
    state = at.session_state["quiz"]
    assert state["difficulty"] == "hard" and state["scope"] == "n.pdf" and len(state["questions"]) == 4

    qs = state["questions"]
    for i in range(2):
        at.radio(key=f"quiz_0_{i}").set_value(qs[i]["answer_index"])
    at.radio(key="quiz_0_2").set_value((qs[2]["answer_index"] + 1) % 4)
    at.run()
    at.button(key="quiz_submit").click().run()
    assert not at.exception
    hist = quiz.load_history(env.dir / "data" / "quiz_history", env.teacher.id)
    assert len(hist) == 1 and (hist[0]["score"], hist[0]["total"], hist[0]["difficulty"]) == (2, 4, "hard")
    assert any("점수 기록" in e.label for e in at.expander)

    at.button(key="quiz_wrong_only").click().run()  # 틀린 2문제(오답 1 + 안 푼 1)만 새 퀴즈로
    assert not at.exception
    again = at.session_state["quiz"]
    assert len(again["questions"]) == 2 and again["retry"] and again["round"] == 1 and not again["submitted"]
    assert env.counter["n"] == 4  # Gemini 를 다시 부르지 않는다
    for i in range(2):
        at.radio(key=f"quiz_1_{i}").set_value(again["questions"][i]["answer_index"])
    at.run()
    at.button(key="quiz_submit").click().run()
    hist = quiz.load_history(env.dir / "data" / "quiz_history", env.teacher.id)
    assert len(hist) == 2 and hist[-1]["retry"] is True and hist[-1]["score"] == 2
    assert "quiz_wrong_only" not in [b.key for b in at.button]  # 다 맞혔으면 버튼이 없다


def test_deleting_teacher_removes_new_per_teacher_files(env):
    at = env.at
    data = env.dir / "data"
    style.save_style(data / "teacher_settings", env.teacher.id, {"style": "exam", "custom": ""})
    quiz.add_history(data / "quiz_history", env.teacher.id, quiz.Result(1, 1, (True,)), "easy", "x")
    lesson.mark_done(data / "lesson_progress", env.teacher.id, "n.pdf", "1장")
    at.button(key="view_setup").click().run()
    at.button(key="confirm_delete_teacher").click().run()
    assert not at.exception
    assert style.load_style(data / "teacher_settings", env.teacher.id) == style.normalize(None)
    assert quiz.load_history(data / "quiz_history", env.teacher.id) == []
    assert lesson.load_progress(data / "lesson_progress", env.teacher.id) == []


def test_chat_has_export_button_only_when_there_are_messages(env):
    at = env.at
    at.button(key="open_quiz").click().run()  # 대화 화면이 아닌 곳에서는 없다
    at.button(key="view_home").click().run()
    at.chat_input(key="home_input").set_value("정규화가 뭐야?").run()  # 대화 화면으로 넘어가 답이 만들어진다
    assert not at.exception and at.session_state["view"] == "chat" and at.session_state["messages"]
    buttons = at.get("download_button")
    assert len(buttons) == 1 and "내보내기" in buttons[0].proto.label
