"""퀴즈: 출제 청크 고르기, 문제 검증, 보기 섞기, 채점, 생성 루프(재시도·중단), 화면 흐름. Gemini 는 가짜."""
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy import quiz
from studybuddy.embedder import Embedder
from studybuddy.knowledge_base import Hit
from studybuddy.llm import LLMError, LLMFormatError, TutorLLM
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
LONG = "가" * 250


def hit(i, text=LONG, page=None):
    return Hit(text=text, source="a.pdf", page_start=page or i, page_end=page or i, distance=0.0)


def good(answer=0, n=4):
    return {"question": "Q?", "choices": [f"보기{k}" for k in range(n)], "answer_index": answer, "explanation": "해설"}


# ------------------------------------------------------------------ 출제 청크 고르기
def test_pick_passages_spreads_over_document_and_skips_short_chunks():
    chunks = [hit(i) for i in range(1, 21)] + [hit(99, text="표지")]  # 짧은 조각은 후보에서 빠진다
    picks = quiz.pick_passages(chunks, 5, random.Random(1))
    assert len(picks) == 5 and all(p.page_start != 99 for p in picks)
    pages = sorted(p.page_start for p in picks)
    for lo, hi in [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]:  # 구간마다 하나씩
        assert sum(lo <= p <= hi for p in pages) == 1


def test_pick_passages_edge_cases():
    few = [hit(1), hit(2)]
    assert quiz.pick_passages(few, 5) == few  # 청크가 부족하면 있는 만큼
    assert quiz.pick_passages([], 5) == []
    shorts = [hit(1, text="짧음"), hit(2, text="짧음2")]
    assert quiz.pick_passages(shorts, 1)  # 전부 짧아도 완전히 비지는 않는다


# ------------------------------------------------------------------ 문제 검증 · 섞기 · 채점
def test_parse_question_accepts_valid_and_fills_source_from_code():
    q = quiz.parse_question(good(2), hit(7))
    assert q.answer_index == 2 and q.source == "a.pdf" and q.pages == "p.7" and q.passage == LONG


@pytest.mark.parametrize("bad", [
    {**good(), "question": "  "},
    {**good(), "choices": ["a", "b", "c"]},
    {**good(), "choices": ["a", "a", "b", "c"]},
    {**good(), "choices": ["a", "", "b", "c"]},
    {**good(), "answer_index": 4},
    {**good(), "answer_index": "0"},
    {**good(), "answer_index": True},
    {"question": "x"},
])
def test_parse_question_rejects_malformed(bad):
    with pytest.raises(ValueError):
        quiz.parse_question(bad, hit(1))


def test_shuffle_keeps_correct_answer_pointing_at_same_text():
    q = quiz.parse_question(good(1), hit(1))
    for seed in range(20):
        s = quiz.shuffle_choices(q, random.Random(seed))
        assert sorted(s.choices) == sorted(q.choices)
        assert s.choices[s.answer_index] == q.choices[q.answer_index] == "보기1"
    assert any(quiz.shuffle_choices(q, random.Random(k)).answer_index != 1 for k in range(20))  # 실제로 섞인다


def test_grade_counts_unanswered_as_wrong_and_accepts_dicts():
    qs = [quiz.parse_question(good(a), hit(1)) for a in (0, 1, 2)]
    r = quiz.grade(qs, [0, 3, None])
    assert (r.score, r.total, r.correct) == (1, 3, (True, False, False))
    assert quiz.grade([q.to_dict() for q in qs], [0, 1, 2]).score == 3


# ------------------------------------------------------------------ 문제 문장 규칙 · 보기별 해설 · 더 묻기
def test_prompt_requires_topic_in_question_and_choice_notes():
    assert "주제" in quiz.SYSTEM_PROMPT and "제시된 자료에서" in quiz.SYSTEM_PROMPT  # 막연한 문제 문장 금지 규칙
    assert "choice_notes" in quiz.SYSTEM_PROMPT and "choice_notes" in quiz.SCHEMA["properties"]


def test_choice_notes_parsed_and_follow_shuffle():
    notes = [f"설명{k}" for k in range(4)]
    q = quiz.parse_question({**good(1), "choice_notes": notes}, hit(1))
    assert q.choice_notes == tuple(notes)
    for seed in range(10):
        s = quiz.shuffle_choices(q, random.Random(seed))
        for k, c in enumerate(s.choices):  # 보기 "보기N" 은 항상 "설명N" 과 붙어 다닌다
            assert s.choice_notes[k] == f"설명{c[-1]}"
    assert q.to_dict()["choice_notes"] == notes


@pytest.mark.parametrize("bad_notes", [None, [], ["a", "b", "c"], ["a", "", "c", "d"], "문자열"])
def test_bad_choice_notes_are_dropped_but_question_kept(bad_notes):
    q = quiz.parse_question({**good(0), "choice_notes": bad_notes}, hit(1))
    assert q.choice_notes == ()
    assert quiz.shuffle_choices(q, random.Random(0)).choice_notes == ()  # 없어도 섞기가 깨지지 않는다


def test_followup_question_mentions_pick_and_answer():
    q = quiz.parse_question(good(2), hit(1)).to_dict()
    wrong = quiz.followup_question(q, 0)
    assert "Q?" in wrong and "①번을 골랐는데 정답은 ③번" in wrong and "보기0" in wrong
    assert "맞혔어요" in quiz.followup_question(q, 2)
    assert "고르지 않았고" in quiz.followup_question(q, None)


# ------------------------------------------------------------------ 생성 루프
class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate_json(self, prompt, system=None, schema=None):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_generate_quiz_builds_one_question_per_passage_with_progress():
    llm, seen = FakeLLM([good(0), good(1)]), []
    qs, errors = quiz.generate_quiz([hit(1), hit(2)], llm, random.Random(0), on_progress=lambda d, t: seen.append((d, t)))
    assert len(qs) == 2 and errors == [] and seen == [(1, 2), (2, 2)]
    assert "a.pdf p.1" in llm.prompts[0] and LONG in llm.prompts[0]  # 자료와 출처가 프롬프트에 들어간다


def test_generate_quiz_retries_bad_format_once_then_skips():
    llm = FakeLLM([good(n=3), good(0), LLMFormatError("json 아님"), LLMFormatError("json 아님")])
    qs, errors = quiz.generate_quiz([hit(1), hit(2)], llm, random.Random(0))
    assert len(qs) == 1 and qs[0].source == "a.pdf"  # 첫 청크: 보기 3개 → 재시도 성공 / 둘째: 두 번 다 실패 → 건너뜀
    assert errors == ["json 아님"] and llm.replies == []


def test_generate_quiz_stops_on_api_error():
    llm = FakeLLM([LLMError("API 키가 올바르지 않거나 권한이 없습니다."), good(0)])
    qs, errors = quiz.generate_quiz([hit(1), hit(2)], llm)
    assert qs == [] and errors == ["API 키가 올바르지 않거나 권한이 없습니다."]
    assert len(llm.replies) == 1  # 두 번째 청크로 넘어가지 않고 멈춘다


# ------------------------------------------------------------------ llm.generate_json / kb.chunks
class JsonModels:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.config = text, error, None

    def generate_content(self, model, contents, config):
        self.config = config
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def llm_with(text=None, error=None):
    models = JsonModels(text, error)
    return TutorLLM("k", "m", client=SimpleNamespace(models=models)), models


def test_generate_json_parses_plain_and_fenced_json_and_sends_schema():
    llm, models = llm_with('{"a": 1}')
    assert llm.generate_json("p", system="s", schema=quiz.SCHEMA) == {"a": 1}
    assert models.config.response_mime_type == "application/json" and models.config.response_schema is not None
    assert llm_with('```json\n{"a": 2}\n```')[0].generate_json("p") == {"a": 2}


def test_generate_json_errors():
    with pytest.raises(LLMFormatError):
        llm_with("그냥 글")[0].generate_json("p")
    with pytest.raises(LLMFormatError):
        llm_with("[1, 2]")[0].generate_json("p")
    with pytest.raises(LLMError) as e:
        llm_with(error=TimeoutError("slow"))[0].generate_json("p")
    assert not isinstance(e.value, LLMFormatError)  # 시간초과는 '형식 오류'가 아니다(재시도 안 함)


def test_knowledge_base_chunks_lists_all_in_document_order(tmp_path):
    from studybuddy.knowledge_base import KnowledgeBase

    kb = KnowledgeBase(tmp_path / "c", FakeEmbedder())
    kb.add_document([chunk("b.pdf", 1, "둘", 2), chunk("b.pdf", 0, "하나", 1)])
    kb.add_document([chunk("a.pdf", 0, "에이", 5)])
    assert [(h.source, h.text) for h in kb.chunks()] == [("a.pdf", "에이"), ("b.pdf", "하나"), ("b.pdf", "둘")]
    assert [h.text for h in kb.chunks("b.pdf")] == ["하나", "둘"]
    assert kb.chunks("없는.pdf") == []


# ------------------------------------------------------------------ 화면 흐름
@pytest.fixture
def qenv(monkeypatch, tmp_path):
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))
    counter = {"n": 0}

    def fake_json(self, prompt, system=None, schema=None):
        counter["n"] += 1
        return {"question": f"문제 {counter['n']}?", "choices": ["가", "나", "다", "라"], "answer_index": 0, "explanation": "해설입니다"}

    monkeypatch.setattr(TutorLLM, "generate_json", fake_json)
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    t = store.create("퀴즈 선생님")
    store.open(t.id).add_document([chunk("n.pdf", i, "내용" * 150, i + 1) for i in range(8)])
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    return SimpleNamespace(at=at, teacher=t, calls=counter, dir=tmp_path)


def test_quiz_flow_make_solve_grade_retry(qenv):
    at = qenv.at
    assert at.session_state["view"] == "home"
    at.button(key="open_quiz").click().run()
    assert at.session_state["view"] == "quiz" and not at.exception
    at.number_input(key="quiz_n").set_value(4).run()
    at.button(key="quiz_make").click().run()
    assert not at.exception and qenv.calls["n"] == 4  # 청크 1개당 1회 호출
    quiz_state = at.session_state["quiz"]
    assert len(quiz_state["questions"]) == 4 and not quiz_state["submitted"]
    assert all(q["source"] == "n.pdf" and q["page_start"] >= 1 for q in quiz_state["questions"])

    # 2문제 맞히고 1문제 틀리고 1문제는 안 풀고 제출
    qs = quiz_state["questions"]
    at.radio(key="quiz_0_0").set_value(qs[0]["answer_index"])
    at.radio(key="quiz_0_1").set_value(qs[1]["answer_index"])
    at.radio(key="quiz_0_2").set_value((qs[2]["answer_index"] + 1) % 4)
    at.run()
    at.button(key="quiz_submit").click().run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "4문제 중 2문제 맞혔어요" in texts  # 점수 카드
    assert "정답" in texts and "오답" in texts and "미응답" in texts and "해설입니다" in texts
    assert "quiz_open_0_0" in [b.key for b in at.button]  # 근거 원문 보기 버튼

    at.button(key="quiz_again").click().run()  # 같은 문제 다시: 선택이 비워진다
    assert at.session_state["quiz"]["round"] == 1 and not at.session_state["quiz"]["submitted"]
    assert at.radio(key="quiz_1_0").value is None
    assert qenv.calls["n"] == 4  # 다시 풀기는 Gemini 를 부르지 않는다

    at.radio(key="quiz_1_0").set_value(0)
    at.run()
    at.button(key="quiz_submit").click().run()
    at.button(key="quiz_new").click().run()  # 새 퀴즈: 만들기 화면으로
    assert at.session_state["quiz"] is None and at.button(key="quiz_make")


def test_quiz_wrong_choice_notes_and_ask_teacher_button(qenv, monkeypatch):
    def with_notes(self, prompt, system=None, schema=None):
        return {"question": "정규화란?", "choices": ["가", "나", "다", "라"], "answer_index": 0, "explanation": "해설",
                "choice_notes": ["가가 맞는 이유", "나가 틀린 이유", "다가 틀린 이유", "라가 틀린 이유"]}

    monkeypatch.setattr(TutorLLM, "generate_json", with_notes)
    at = qenv.at
    at.button(key="open_quiz").click().run()
    at.button(key="quiz_make").click().run()
    qs = at.session_state["quiz"]["questions"]
    assert len(qs[0]["choice_notes"]) == 4
    wrong = (qs[0]["answer_index"] + 1) % 4
    at.radio(key="quiz_0_0").set_value(wrong)
    at.run()
    at.button(key="quiz_submit").click().run()
    assert not at.exception
    assert any("보기별 해설" in e.label for e in at.expander)
    assert "틀린 이유" in " ".join(m.value for m in at.markdown)

    at.button(key="quiz_ask_0_0").click().run()  # 선생님께 더 묻기 → 대화 화면, 문제·내 답·정답이 담긴 질문
    assert not at.exception and at.session_state["view"] == "chat"
    asked = " ".join(m.value for m in at.chat_message[0].markdown) if at.chat_message else ""
    assert "정규화란?" in asked and "골랐는데 정답은" in asked


def test_old_quiz_without_choice_notes_still_renders(qenv):
    at = qenv.at
    at.button(key="open_quiz").click().run()
    at.button(key="quiz_make").click().run()
    state = at.session_state["quiz"]
    for q in state["questions"]:
        q.pop("choice_notes", None)  # 이 기능이 생기기 전에 저장된 퀴즈
    at.radio(key="quiz_0_0").set_value(0)
    at.run()
    at.button(key="quiz_submit").click().run()
    assert not at.exception and not [e for e in at.expander if "보기별" in e.label]
    assert "quiz_ask_0_0" in [b.key for b in at.button]


def test_unit_quiz_uses_only_chunks_in_the_unit_pages(qenv):
    from studybuddy.materials import MaterialStore
    from test_outline import BOOK, make_pdf

    MaterialStore(qenv.dir / "data" / "materials").save(qenv.teacher.id, "n.pdf", make_pdf(BOOK))
    at = qenv.at
    at.button(key="open_quiz").click().run()
    unit_box = at.selectbox(key="quiz_unit_n.pdf")  # 단원이 있는 자료(여기선 하나뿐이라 출제 범위 상자는 없다)
    labels = [o for o in unit_box.options]
    pick = next(i for i, o in enumerate(labels) if "Subject Two Advanced" in o)
    unit_box.select_index(pick).run()
    at.number_input(key="quiz_n").set_value(5).run()
    at.button(key="quiz_make").click().run()
    assert not at.exception
    pages = {q["page_start"] for q in at.session_state["quiz"]["questions"]}
    assert pages and pages <= {5, 6}  # 5~6쪽(과목 2)의 조각에서만 출제


def test_quiz_shows_error_when_generation_fails(qenv, monkeypatch):
    def broken(self, prompt, system=None, schema=None):
        raise LLMError("API 키가 올바르지 않거나 권한이 없습니다.")

    monkeypatch.setattr(TutorLLM, "generate_json", broken)
    at = qenv.at
    at.button(key="open_quiz").click().run()
    at.button(key="quiz_make").click().run()
    assert not at.exception and at.session_state["quiz"] is None
    assert any("API 키" in e.value for e in at.error)


def test_quiz_needs_materials_and_other_teacher_quiz_is_dropped(qenv, tmp_path):
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    empty = store.create("빈 선생님")
    at = qenv.at
    at.button(key="open_quiz").click().run()
    at.button(key="quiz_make").click().run()
    assert at.session_state["quiz"] is not None
    at.session_state["teacher_id"] = empty.id  # 다른 선생님으로 바뀌면 이전 퀴즈는 버려진다
    at.session_state["view"] = "quiz"
    at.run()
    assert not at.exception and at.session_state["quiz"] is None
    assert any("공부한 자료" in i.value for i in at.info)


def test_quiz_button_disabled_without_materials(qenv, tmp_path):
    store = TeacherStore(tmp_path / "data" / "chroma", FakeEmbedder())
    empty = store.create("자료 없는 선생님")
    at = qenv.at.run()  # 새로 만든 선생님이 사이드바에 보이도록 다시 그린다
    at.sidebar.button(key=f"pick_{empty.id}").click().run()  # 자료가 없으면 자료 관리로 간다
    at.button(key="view_home").click().run()
    assert at.button(key="open_quiz").disabled


# ------------------------------------------------------------------ 저장: 나갔다 들어와도 내 답이 남는다
def test_save_load_delete_quiz_roundtrip_and_corrupt_file(tmp_path):
    state = {"teacher": "t1", "questions": [good()], "round": 2, "submitted": True, "selected": [1], "skipped": 0}
    quiz.save_quiz(tmp_path / "q", "t1", state)
    loaded = quiz.load_quiz(tmp_path / "q", "t1")
    assert loaded["selected"] == [1] and loaded["round"] == 2 and loaded["draft"] == []
    assert quiz.load_quiz(tmp_path / "q", "other") is None
    (tmp_path / "q" / "t1.json").write_text("{깨진 파일", encoding="utf-8")
    assert quiz.load_quiz(tmp_path / "q", "t1") is None  # 깨져도 앱이 죽지 않는다
    quiz.save_quiz(tmp_path / "q", "t1", state)
    quiz.delete_quiz(tmp_path / "q", "t1")
    quiz.delete_quiz(tmp_path / "q", "t1")  # 없어도 오류 없음
    assert quiz.load_quiz(tmp_path / "q", "t1") is None


def test_quiz_answers_survive_leaving_and_returning(qenv):
    at = qenv.at
    at.button(key="open_quiz").click().run()
    at.button(key="quiz_make").click().run()
    n = len(at.session_state["quiz"]["questions"])
    at.radio(key="quiz_0_0").set_value(2)
    at.run()
    at.radio(key="quiz_0_1").set_value(0)
    at.run()
    # 1) 풀다가 나가기(제출 전) → 풀던 답이 남아 있다
    at.session_state["quiz"] = None  # 화면 상태가 사라진 것처럼(새로고침/앱 재시작과 같은 효과)
    at.session_state["view"] = "home"
    at.run()
    assert any("풀던 퀴즈" in m.value for m in at.markdown)
    at.button(key="open_quiz").click().run()
    assert not at.exception
    assert at.radio(key="quiz_0_0").value == 2 and at.radio(key="quiz_0_1").value == 0
    assert at.radio(key="quiz_0_2").value is None
    # 2) 제출하고 나가기 → 채점 결과와 내 답이 그대로 보인다
    for i in range(n):
        at.radio(key=f"quiz_0_{i}").set_value(0 if i != 0 else 3)
    at.run()
    at.button(key="quiz_submit").click().run()
    shown = list(at.session_state["quiz"]["selected"])  # 채점 뒤에는 보기를 라디오가 아닌 카드로 그린다
    at.session_state["quiz"] = None
    at.session_state["view"] = "home"
    at.run()
    assert any("지난 퀴즈" in m.value and f"{n}문제 중" in m.value for m in at.markdown)
    at.button(key="open_quiz").click().run()
    assert not at.exception and at.session_state["quiz"]["submitted"]
    assert list(at.session_state["quiz"]["selected"]) == shown
    assert any("맞혔어요" in m.value for m in at.markdown)
    assert qenv.calls["n"] == n  # 불러오기는 Gemini 를 부르지 않는다
    # 3) 새 퀴즈를 만들면 저장본이 사라진다
    at.button(key="quiz_new").click().run()
    assert quiz.load_quiz(qenv.dir / "data" / "quizzes", qenv.teacher.id) is None


def test_strip_choice_numbers_replaces_numbered_references():
    from studybuddy.quiz import strip_choice_numbers

    assert strip_choice_numbers("따라서 3번 설명이 자료와 부합합니다.") == "따라서 이 설명이 자료와 부합합니다."
    assert strip_choice_numbers("②번 보기가 정답입니다") == "이 보기가 정답입니다"
    assert strip_choice_numbers("제2정규화는 부분 종속 제거, 1번째 항목") == "제2정규화는 부분 종속 제거, 1번째 항목"
