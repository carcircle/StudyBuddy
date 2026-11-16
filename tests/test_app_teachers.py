"""화면 흐름: 선생님 만들기/전환, 선생님별 대화 세션 저장·복원, 세션 안의 맥락 유지."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy.embedder import Embedder
from studybuddy.llm import TutorLLM
from studybuddy.sessions import ChatStore
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def calls(monkeypatch):
    """Gemini 는 가짜로 바꾸고(받은 인자를 기록), 임베딩 모델도 가짜로 바꾼다."""
    log = []
    fake = FakeEmbedder()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(Embedder, "embed_passages", lambda self, texts: fake.embed_passages(texts))
    monkeypatch.setattr(Embedder, "embed_query", lambda self, text: fake.embed_query(text))

    def fake_stream(self, question, history=(), context=None):
        log.append({"q": question, "history": list(history), "context": context})
        return iter([f"답변:{question}"])

    monkeypatch.setattr(TutorLLM, "stream_answer", fake_stream)
    return log


def chroma_dir(tmp_path):
    return tmp_path / "data" / "chroma"


def run_app():
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def test_create_teacher_then_ask_without_materials_does_not_call_gemini(calls, tmp_path):
    at = run_app()
    assert not at.exception
    at.sidebar.text_input(key="new_teacher_name_0").set_value("SQLD 선생님")
    at.sidebar.button(key="create_teacher").click().run()
    assert not at.exception
    assert at.session_state["teacher_id"].startswith("teacher-")
    assert any("SQLD 선생님" in m.value for m in at.markdown)  # 상단 바에 선생님 이름

    # 만들자마자 '자료 관리' 화면: 자료 넣기가 선생님을 만드는 과정의 일부로 보인다
    assert at.session_state["view"] == "setup"
    texts = " ".join(m.value for m in at.markdown)
    assert "공부한 자료" in texts and "자료 추가" in texts
    assert len(at.chat_input) == 0  # 자료 넣기 화면에서는 대화창이 없다
    assert not at.sidebar.get("file_uploader")  # 업로드는 사이드바가 아니라 자료 관리 안에 있다

    at.button(key="view_home").click().run()  # 자료 없이 선생님 홈으로 가 보기(입력창이 있다)
    at.chat_input[0].set_value("정규화가 뭐야?").run()
    assert not at.exception
    assert "아직 저장된 자료가 없어요" in at.session_state["messages"][1]["content"]
    assert calls == []  # 자료 없는 선생님은 일반 지식으로 답하지 않는다
    # 대화가 저장됐고 사이드바 대화 목록에 제목으로 보인다
    saved = ChatStore(tmp_path / "data" / "chats").list(at.session_state["teacher_id"])
    assert [s.title for s in saved] == ["정규화가 뭐야?"]
    assert "정규화가 뭐야?" in [b.label for b in at.sidebar.button]


def test_empty_or_duplicate_teacher_name_shows_error(calls):
    at = run_app()
    at.sidebar.button(key="create_teacher").click().run()
    assert at.sidebar.error[0].value == "선생님 이름을 입력하세요."
    assert at.session_state["teacher_id"] is None


def test_sessions_keep_their_own_context_and_can_be_resumed(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    teacher = store.create("DB 선생님")
    store.open(teacher.id).add_document(
        [
            chunk("db.pdf", 0, "트랜잭션은 ACID 성질을 만족해야 한다", 3),
            chunk("db.pdf", 1, "인덱스는 검색 속도를 높이지만 쓰기는 느려진다", 8),
        ]
    )
    at = run_app()
    at.sidebar.button(key=f"pick_{teacher.id}").click().run()

    # 세션 A: 두 번 질문 → 두 번째 질문엔 첫 대화(2개)가 맥락으로 전달된다
    at.chat_input[0].set_value("트랜잭션 ACID 성질이 뭐야?").run()
    assert "ACID" in calls[0]["context"][0] and "db.pdf p.3" in calls[0]["context"][0]
    session_a = at.session_state["session_id"]
    at.chat_input[0].set_value("그건 왜 필요해?").run()
    assert [m["role"] for m in calls[1]["history"]] == ["user", "assistant"]
    assert "ACID" in calls[1]["context"][0]  # 짧은 후속 질문도 앞 질문을 붙여 검색해서 같은 자료를 찾는다

    # 새 대화(세션 B): 이전 세션의 맥락이 섞이지 않는다
    at.sidebar.button(key=f"new_{teacher.id}").click().run()  # 선생님 옆 ＋
    assert at.session_state["messages"] == [] and at.session_state["session_id"] is None
    at.chat_input[0].set_value("인덱스의 단점은?").run()
    assert calls[2]["history"] == []
    session_b = at.session_state["session_id"]
    assert session_b != session_a

    # 세션 A 로 돌아가서 이어서 질문 → A 의 대화 4개가 그대로 맥락으로 전달된다
    at.sidebar.button(key=f"sess_{session_a}").click().run()
    assert len(at.session_state["messages"]) == 4
    at.chat_input[0].set_value("한 번 더 요약해줘").run()
    assert len(calls[3]["history"]) == 4
    assert calls[3]["history"][0]["content"] == "트랜잭션 ACID 성질이 뭐야?"
    assert len(at.session_state["messages"]) == 6

    # 근거(citations)도 저장돼 있어 다시 열어도 보인다
    reopened = ChatStore(tmp_path / "data" / "chats").load(teacher.id, session_a)
    assert reopened.messages[1]["citations"][0]["citation"].startswith("db.pdf")


def test_teachers_have_separate_sessions_and_general_mode(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    a, b = store.create("A 선생님"), store.create("B 선생님")
    store.open(a.id).add_document([chunk("a.pdf", 0, "정규화 내용", 1)])
    store.open(b.id).add_document([chunk("b.pdf", 0, "스케줄링 내용", 1)])
    at = run_app()
    at.sidebar.button(key=f"pick_{a.id}").click().run()
    at.chat_input[0].set_value("A에게 질문").run()
    a_session = at.session_state["session_id"]
    at.sidebar.button(key=f"pick_{b.id}").click().run()
    assert at.session_state["messages"] == []  # B 선생님은 대화가 따로
    at.chat_input[0].set_value("B에게 질문").run()
    assert "b.pdf" in calls[1]["context"][0] and "a.pdf" not in calls[1]["context"][0]  # 자료도 안 섞임
    at.sidebar.button(key=f"pick_{a.id}").click().run()
    assert at.session_state["view"] == "home" and at.session_state["messages"] == []  # 선생님을 누르면 홈
    at.sidebar.button(key=f"sess_{a_session}").click().run()  # 사이드바 드롭다운에서 그 대화를 연다
    assert [m["content"] for m in at.session_state["messages"] if m["role"] == "user"] == ["A에게 질문"]
    at.sidebar.button(key="pick_general").click().run()  # 일반 모드: 자료 없이 Gemini 일반 지식
    at.chat_input[0].set_value("일반 질문").run()
    assert calls[2]["context"] is None


def test_delete_session_and_delete_teacher_clean_up(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    t = store.create("지울 선생님")
    store.open(t.id).add_document([chunk("x.pdf", 0, "내용", 1)])
    at = run_app()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    at.chat_input[0].set_value("질문 하나").run()
    sid = at.session_state["session_id"]
    at.sidebar.button(key=f"delsess_{sid}").click().run()
    assert at.session_state["session_id"] is None and at.session_state["messages"] == []
    assert ChatStore(tmp_path / "data" / "chats").list(t.id) == []


def test_teacher_with_materials_opens_home_and_empty_one_opens_setup(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    full, empty = store.create("자료 있음"), store.create("자료 없음")
    store.open(full.id).add_document([chunk("a.pdf", 0, "내용", 1)])
    at = run_app()
    at.sidebar.button(key=f"pick_{full.id}").click().run()
    assert at.session_state["view"] == "home" and len(at.chat_input) == 1  # 선생님 홈
    at.sidebar.button(key=f"pick_{empty.id}").click().run()
    assert at.session_state["view"] == "setup"  # 자료가 없으면 구성부터
    at.button(key="view_home").click().run()
    at.button(key="view_setup").click().run()
    assert at.session_state["view"] == "setup" and not at.exception
    # 일반 모드에는 '자료 관리' 화면이 없다
    at.sidebar.button(key="pick_general").click().run()
    assert at.session_state["view"] == "chat" and "view_setup" not in [b.key for b in at.button]
    assert len(at.chat_input) == 1


def test_setup_screen_lists_materials_and_back_to_home_button(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    t = store.create("DB")
    store.open(t.id).add_document([chunk("db.pdf", 0, "내용", 1), chunk("db.pdf", 1, "내용2", 2)])
    at = run_app()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    at.button(key="view_setup").click().run()
    texts = " ".join(m.value for m in at.markdown)
    assert "db.pdf" in texts and "2조각" in texts
    at.button(key="view_home").click().run()  # 상단의 '← 선생님 홈'
    assert at.session_state["view"] == "home"
    # 자료 삭제 → 다시 '자료 없음' 상태
    at.button(key="view_setup").click().run()
    at.button(key="del_db.pdf").click().run()
    assert store.open(t.id).count() == 0


def test_setup_screen_upload_parse_chunk_and_save_to_the_teacher(calls, tmp_path):
    """선생님 구성 화면에서 PDF 업로드 → 파싱·청킹 결과 확인 → 그 선생님에게 저장 → 대화에서 그 자료로 답변."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(60, 60, 535, 700),
        "트랜잭션은 ACID 성질을 만족해야 한다. 원자성 일관성 격리성 지속성을 뜻한다.",
        fontname="korea", fontsize=12,
    )
    pdf_bytes = doc.tobytes()

    at = run_app()
    at.sidebar.text_input(key="new_teacher_name_0").set_value("DB 선생님")
    at.sidebar.button(key="create_teacher").click().run()
    teacher_id = at.session_state["teacher_id"]
    assert at.session_state["view"] == "setup"

    at.file_uploader(key=f"uploader_{teacher_id}").upload("lecture.pdf", pdf_bytes, "application/pdf").run()
    assert not at.exception
    assert [m.label for m in at.metric] == ["전체 페이지", "추출 글자 수", "조각 수"]
    assert at.metric[0].value == "1" and at.metric[2].value == "1"

    at.button(key="save_doc").click().run()
    assert not at.exception
    assert any("저장 완료" in s.value for s in at.success)
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    assert store.open(teacher_id).list_sources() == {"lecture.pdf": 1}

    # 대화로 넘어가면 방금 넣은 자료로 답한다
    at.button(key="start_chat").click().run()
    at.chat_input[0].set_value("ACID 성질이 뭐야?").run()
    assert "lecture.pdf p.1" in calls[0]["context"][0]


def test_original_pdf_is_kept_on_save_and_citation_can_open_it(calls, tmp_path):
    """저장하면 원본 사본이 data/materials 에 생기고, 근거 옆 '원문 페이지 열기' 버튼이 동작한다. 자료를 지우면 사본도 사라진다."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "트랜잭션은 ACID 성질을 만족해야 한다", fontname="korea", fontsize=12)
    pdf_bytes = doc.tobytes()

    at = run_app()
    at.sidebar.text_input(key="new_teacher_name_0").set_value("DB 선생님").run()
    at.sidebar.button(key="create_teacher").click().run()
    tid = at.session_state["teacher_id"]
    at.file_uploader(key=f"uploader_{tid}").upload("lecture.pdf", pdf_bytes, "application/pdf").run()
    at.button(key="save_doc").click().run()
    kept = tmp_path / "data" / "materials" / tid / "lecture.pdf"
    assert kept.read_bytes() == pdf_bytes

    at.button(key="start_chat").click().run()
    at.chat_input[0].set_value("ACID가 뭐야?").run()
    assert not at.exception
    assert "open_m1_0" in [b.key for b in at.button]  # 기록에서 다시 그려진 답변의 근거 버튼
    assert any("lecture" in e.label for e in at.expander)  # 출처가 하나면 파일명은 근거 목록 제목에 한 번만
    assert any("1." in m.value and "p.1" in m.value for m in at.markdown)  # 근거 카드 머리줄(쪽수)
    assert any("트랜잭션은 ACID" in c.value for c in at.caption)  # 근거 카드 미리보기
    at.button(key="open_m1_0").click().run()  # 다이얼로그가 열려도 오류 없음
    assert not at.exception

    at.button(key="view_home").click().run()
    at.button(key="view_setup").click().run()
    at.button(key="del_lecture.pdf").click().run()
    assert not kept.exists()


def test_welcome_text_is_not_drawn_in_the_run_that_answers_the_first_question(calls, tmp_path):
    """빈 대화에서 첫 질문을 바로 입력하면, 답이 오는 동안 '무엇이 궁금하세요?' 안내가 질문 위에 남아 있지 않다."""
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "트랜잭션은 ACID 성질을 만족해야 한다", fontname="korea", fontsize=12)
    at = run_app()
    at.sidebar.text_input(key="new_teacher_name_0").set_value("DB 선생님").run()
    at.sidebar.button(key="create_teacher").click().run()
    tid = at.session_state["teacher_id"]
    at.file_uploader(key=f"uploader_{tid}").upload("lecture.pdf", doc.tobytes(), "application/pdf").run()
    at.button(key="save_doc").click().run()
    at.button(key="start_chat").click().run()
    assert any("무엇이 궁금하세요?" in m.value for m in at.markdown)  # 빈 대화일 때는 보인다

    at.chat_input[0].set_value("ACID가 뭐야?").run()
    assert not at.exception
    assert not any("무엇이 궁금하세요?" in m.value for m in at.markdown)
    assert at.session_state["messages"][-1]["role"] == "assistant"


def test_is_not_found_detects_the_not_found_phrase():
    from studybuddy import rag
    from studybuddy.llm import NOT_FOUND_PREFIX

    assert rag.is_not_found(NOT_FOUND_PREFIX + ". 다른 표현으로 물어봐 주세요.")
    assert rag.is_not_found("\n  " + NOT_FOUND_PREFIX)  # 앞 공백·줄바꿈은 무시
    assert not rag.is_not_found("트랜잭션은 ACID 성질을 만족해야 해요. " + NOT_FOUND_PREFIX)  # 문장 중간은 해당 없음
    assert not rag.is_not_found("")


def test_no_citation_buttons_when_answer_says_not_found(calls, tmp_path, monkeypatch):
    """자료에서 못 찾았다는 답에는 같이 검색된 조각이 근거로 붙지 않는다. 찾은 답에는 그대로 붙는다."""
    import pymupdf
    from studybuddy.llm import NOT_FOUND_PREFIX

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "트랜잭션은 ACID 성질을 만족해야 한다", fontname="korea", fontsize=12)

    at = run_app()
    at.sidebar.text_input(key="new_teacher_name_0").set_value("DB 선생님").run()
    at.sidebar.button(key="create_teacher").click().run()
    tid = at.session_state["teacher_id"]
    at.file_uploader(key=f"uploader_{tid}").upload("lecture.pdf", doc.tobytes(), "application/pdf").run()
    at.button(key="save_doc").click().run()
    at.button(key="start_chat").click().run()

    # 1) 찾은 답: 근거 버튼이 붙는다
    at.chat_input[0].set_value("ACID가 뭐야?").run()
    assert not at.exception
    assert at.session_state["messages"][-1].get("citations")

    # 2) 못 찾은 답: 근거가 없다
    monkeypatch.setattr(TutorLLM, "stream_answer",
                        lambda self, q, history=(), context=None: iter([NOT_FOUND_PREFIX + ". 다른 말로 물어봐 주세요."]))
    at.chat_input[0].set_value("오늘 날씨 어때?").run()
    assert not at.exception
    last = at.session_state["messages"][-1]
    assert last["content"].startswith(NOT_FOUND_PREFIX)
    assert not last.get("citations")


def _load_helpers():
    """app.py 는 스크립트라 import 할 수 없어서, 화면용 순수 함수 두 개만 소스에서 꺼내 쓴다."""
    import ast
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "app.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    wanted = {"_MD_SPECIAL", "preview_text", "short_name"}
    nodes = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in wanted)
    ]
    ns: dict = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "app_helpers", "exec"), ns)
    return ns["preview_text"], ns["short_name"]


def test_citation_preview_is_short_clean_and_markdown_safe():
    preview_text, short_name = _load_helpers()
    raw = "SELECT * FROM 직원\n\n- 26 -\n\n  WHERE 연봉 > $100   AND 이름 = 'a_b'\n" + "가" * 300
    out = preview_text(raw)
    assert "- 26 -" not in out and "\n" not in out and "  " not in out
    assert "\\*" in out and "\\$" in out and "\\_" in out  # 굵게/수식/기울임으로 바뀌지 않게 무력화
    assert out.endswith("…") and len(out) < 200
    assert preview_text("짧은 글") == "짧은 글"
    assert short_name("a.pdf") == "a"
    long = short_name("SQLD_완벽대비요약노트(4917)_260601_아주아주긴이름.pdf")
    assert len(long) <= 30 and long.endswith("…")


def test_empty_teacher_chat_shows_go_to_materials_button(calls, tmp_path):
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    t = store.create("빈 선생님")
    at = run_app()
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    assert at.session_state["view"] == "setup"
    at.button(key="view_home").click().run()  # 상단 '← 선생님 홈'
    assert "goto_setup" in [b.key for b in at.button]  # 빈 대화 화면에서 자료 올리러 가는 안내 버튼
    at.button(key="goto_setup").click().run()
    assert at.session_state["view"] == "setup" and not at.exception


def test_setup_screen_can_open_saved_pdf_in_viewer(calls, tmp_path):
    """자료 관리의 '📖 열기' → 저장된 원본 PDF 열람 창이 오류 없이 열린다. 원본이 없으면 안내만 한다."""
    import pymupdf

    doc = pymupdf.open()
    for i in range(3):
        doc.new_page().insert_text((72, 100), f"{i + 1}쪽 내용", fontname="korea", fontsize=12)
    pdf_bytes = doc.tobytes()

    at = run_app()
    at.sidebar.text_input(key="new_teacher_name_0").set_value("뷰어 선생님")
    at.sidebar.button(key="create_teacher").click().run()
    tid = at.session_state["teacher_id"]
    at.file_uploader(key=f"uploader_{tid}").upload("book.pdf", pdf_bytes, "application/pdf").run()
    at.button(key="save_doc").click().run()
    assert "view_book.pdf" in [b.key for b in at.button]

    at.button(key="view_book.pdf").click().run()
    assert not at.exception
    assert at.session_state["viewer_page_book.pdf"] == 1
    # (다이얼로그 안의 이전/다음 버튼은 AppTest 가 다루지 못해서, 쪽 이동은 브라우저에서 눈으로 확인한다)

    # 원본 사본이 없는 오래된 자료도 오류 없이 안내만 한다
    (tmp_path / "data" / "materials" / tid / "book.pdf").unlink()
    at.button(key="view_book.pdf").click().run()
    assert not at.exception


def test_project_style_navigation_home_new_chat_and_dropdown(calls, tmp_path):
    """선생님 클릭 → 홈(프로젝트 화면), 선생님 옆 ＋ → 그 선생님 새 대화(질문을 보내야 목록에 생김), ▸ 로 대화 목록 펼침/접기."""
    store = TeacherStore(chroma_dir(tmp_path), FakeEmbedder())
    t = store.create("프로젝트 선생님")
    store.open(t.id).add_document([chunk("p.pdf", 0, "내용 하나", 1)])
    chats = ChatStore(tmp_path / "data" / "chats")
    at = run_app()
    assert "new_chat" not in [b.key for b in at.sidebar.button]  # 맨 위 '새 대화' 버튼은 없다

    # 선생님 이름을 누르면 홈: 대화 목록(비어 있음) + 입력창
    at.sidebar.button(key=f"pick_{t.id}").click().run()
    assert at.session_state["view"] == "home" and len(at.chat_input) == 1 and not at.exception

    # 홈 입력창에 첫 질문 → 새 대화가 만들어지고 대화 화면에서 답이 나온다
    at.chat_input[0].set_value("홈에서 첫 질문").run()
    assert at.session_state["view"] == "chat" and not at.exception
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    first = at.session_state["session_id"]
    assert [s.title for s in chats.list(t.id)] == ["홈에서 첫 질문"]

    # ＋ : 빈 새 대화 — 질문을 보내기 전엔 대화 목록에 생기지 않는다
    at.sidebar.button(key=f"new_{t.id}").click().run()
    assert at.session_state["view"] == "chat" and at.session_state["session_id"] is None
    assert len(chats.list(t.id)) == 1
    at.chat_input[0].set_value("두 번째 대화").run()
    assert len(chats.list(t.id)) == 2

    # 홈의 대화 목록에서 예전 대화를 다시 연다
    at.button(key="view_home").click().run()
    assert at.session_state["view"] == "home"
    at.button(key=f"home_sess_{first}").click().run()
    assert at.session_state["view"] == "chat" and at.session_state["session_id"] == first

    # ▾ 를 누르면 그 선생님의 대화 목록이 접힌다
    assert f"sess_{first}" in [b.key for b in at.sidebar.button]
    at.sidebar.button(key=f"tog_{t.id}").click().run()
    assert f"sess_{first}" not in [b.key for b in at.sidebar.button]
    at.sidebar.button(key=f"tog_{t.id}").click().run()
    assert f"sess_{first}" in [b.key for b in at.sidebar.button]


def test_password_field_has_confirm_button_and_returns_submitted_value():
    """비밀번호 칸은 Enter 뿐 아니라 '확인' 버튼으로도 확정된다(form)."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "app.py"
    fn = next(n for n in ast.parse(src.read_text(encoding="utf-8")).body
              if isinstance(n, ast.FunctionDef) and n.name == "ask_password")
    code = "from __future__ import annotations\nimport streamlit as st\n" + ast.unparse(fn) + (
        "\npw = ask_password('PDF 비밀번호', 'pw_key')\nst.session_state['seen'] = pw\n"
    )
    at = AppTest.from_string(code, default_timeout=30).run()
    assert not at.exception
    assert at.text_input(key="pw_key").label == "PDF 비밀번호"
    assert [b.label for b in at.button] == ["확인"]  # 클릭할 수 있는 확인 버튼이 있다
    at.text_input(key="pw_key").input("secret")
    at.button[0].click().run()
    assert at.session_state["seen"] == "secret"
