"""선생님 / 대화 세션 저장 + 화면 흐름 테스트 (진짜 임베딩 모델·Gemini 없이)."""
import pytest

from studybuddy.chunker import Chunk
from studybuddy.rag import build_search_query
from studybuddy.sessions import GENERAL, ChatStore, make_title
from studybuddy.teachers import TeacherError, TeacherStore
from test_knowledge_base import FakeEmbedder, chunk


# ------------------------------------------------------------------ 선생님
@pytest.fixture
def store(tmp_path):
    return TeacherStore(tmp_path / "chroma", FakeEmbedder())


def test_create_list_and_persist(store, tmp_path):
    a = store.create("  SQLD   선생님 ")
    b = store.create("정보처리기사 선생님")
    assert a.name == "SQLD 선생님" and a.id.startswith("teacher-")
    assert [t.name for t in store.list()] == ["SQLD 선생님", "정보처리기사 선생님"]
    again = TeacherStore(tmp_path / "chroma", FakeEmbedder())  # 앱을 껐다 켠 상황
    assert [t.id for t in again.list()] == [a.id, b.id]


@pytest.mark.parametrize("bad,msg", [("", "입력"), ("   ", "입력"), ("가" * 31, "이하")])
def test_create_rejects_bad_names(store, bad, msg):
    with pytest.raises(TeacherError, match=msg):
        store.create(bad)


def test_duplicate_name_rejected_case_insensitive(store):
    store.create("SQLD")
    with pytest.raises(TeacherError, match="이미"):
        store.create("sqld")


def test_each_teacher_has_isolated_materials(store):
    sql = store.create("SQLD")
    eng = store.create("정보처리기사")
    store.open(sql.id).add_document([chunk("sqld.pdf", 0, "정규화는 중복을 줄이는 과정이다", 1)])
    store.open(eng.id).add_document([chunk("eng.pdf", 0, "프로세스 스케줄링은 CPU 시간을 배분한다", 1)])
    assert store.open(sql.id).list_sources() == {"sqld.pdf": 1}
    assert [h.source for h in store.open(eng.id).search("정규화")] == ["eng.pdf"]  # SQLD 자료가 안 섞임


def test_delete_teacher_removes_materials_and_unknown_id_errors(store):
    t = store.create("지울 선생님")
    store.open(t.id).add_document([chunk("x.pdf", 0, "내용", 1)])
    store.delete(t.id)
    assert store.list() == []
    with pytest.raises(TeacherError):
        store.open(t.id)
    with pytest.raises(TeacherError):
        store.open("../etc")


# ------------------------------------------------------------------ 대화 세션
def test_session_roundtrip_and_order(tmp_path):
    cs = ChatStore(tmp_path / "chats")
    s1 = cs.new_session("정규화가 뭐야?")
    s1.messages = [{"role": "user", "content": "정규화가 뭐야?"}, {"role": "assistant", "content": "중복을 줄여요", "citations": [{"citation": "a.pdf p.1"}]}]
    cs.save(GENERAL, s1)
    s2 = cs.new_session("트랜잭션")
    s2.messages = [{"role": "user", "content": "트랜잭션"}]
    cs.save(GENERAL, s2)
    assert [s.title for s in cs.list(GENERAL)] == ["트랜잭션", "정규화가 뭐야?"]  # 최근 대화가 위
    loaded = cs.load(GENERAL, s1.id)
    assert loaded.messages == s1.messages  # 근거까지 그대로 복원
    cs.save(GENERAL, s1)  # s1 에 이어서 대화 → 맨 위로
    assert cs.list(GENERAL)[0].id == s1.id


def test_sessions_are_separate_per_teacher_and_deletable(tmp_path):
    cs = ChatStore(tmp_path / "chats")
    s = cs.new_session("질문")
    cs.save("teacher-abcdef12", s)
    assert cs.list("teacher-12345678") == [] and cs.list(GENERAL) == []
    cs.delete("teacher-abcdef12", s.id)
    assert cs.list("teacher-abcdef12") == []
    cs.save("teacher-abcdef12", s)
    cs.delete_all("teacher-abcdef12")
    assert cs.list("teacher-abcdef12") == []


def test_chat_store_rejects_path_tricks_and_skips_broken_files(tmp_path):
    cs = ChatStore(tmp_path / "chats")
    with pytest.raises(ValueError):
        cs.list("../../etc")
    with pytest.raises(ValueError):
        cs.load(GENERAL, "../secret")
    s = cs.new_session("ok")
    cs.save(GENERAL, s)
    (tmp_path / "chats" / GENERAL / "aaaaaaaaaaaa.json").write_text("{깨진", encoding="utf-8")
    assert [x.id for x in cs.list(GENERAL)] == [s.id]


def test_make_title_truncates():
    assert make_title("  짧은   질문 ") == "짧은 질문"
    assert make_title("가" * 40) == "가" * 24 + "…"


def test_followup_question_borrows_previous_question_for_search():
    history = [{"role": "user", "content": "트랜잭션 ACID가 뭐야?"}, {"role": "assistant", "content": "..."}]
    assert build_search_query("그건 왜 필요해?", history) == "트랜잭션 ACID가 뭐야? 그건 왜 필요해?"
    long_q = "인덱스를 만들면 쓰기 성능이 떨어지는 이유를 자세히 설명해줘"
    assert build_search_query(long_q, history) == long_q
    assert build_search_query("왜?", []) == "왜?"
