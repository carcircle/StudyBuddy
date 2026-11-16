"""Chroma '낡은 연결' 오류(hnsw segment reader … Nothing found on disk)가 나면 연결을 새로 열고 한 번 다시 시도하는지."""
import pytest

from studybuddy.knowledge_base import KnowledgeBase, is_stale_index_error
from studybuddy.teachers import TeacherStore
from tests.test_knowledge_base import FakeEmbedder, chunk


class InternalError(Exception):  # chromadb.errors.InternalError 와 같은 이름
    pass


class BrokenOnce:
    """처음 query/get 은 낡은 연결 오류를 내고, 그 뒤엔 진짜 컬렉션에 맡긴다."""

    def __init__(self, real, fails=1):
        self._real, self.fails = real, fails

    def _maybe_fail(self):
        if self.fails > 0:
            self.fails -= 1
            raise InternalError("Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk")

    def query(self, **kw):
        self._maybe_fail()
        return self._real.query(**kw)

    def get(self, **kw):
        return self._real.get(**kw)

    def count(self):
        return self._real.count()


@pytest.fixture
def store(tmp_path):
    s = TeacherStore(tmp_path / "chroma", FakeEmbedder())
    t = s.create("테스트")
    kb = s.open(t.id)
    kb.add_document([chunk("a.pdf", 0, "정렬 순서와 NULL 값 처리", 1), chunk("a.pdf", 1, "조인 종류 설명", 2)])
    return s, t, kb


def test_error_detection():
    assert is_stale_index_error(InternalError("x"))
    assert is_stale_index_error(RuntimeError("Error creating hnsw segment reader"))
    assert not is_stale_index_error(ValueError("다른 오류"))


def test_search_retries_once_after_stale_error(store):
    s, t, kb = store
    kb._col = BrokenOnce(kb._col)
    hits = kb.search("NULL 정렬", top_k=1)
    assert hits and hits[0].source == "a.pdf"
    assert not isinstance(kb._col, BrokenOnce)  # 새로 연 컬렉션으로 바뀜


def test_second_failure_is_raised(store):
    s, t, kb = store

    class AlwaysBroken(BrokenOnce):
        def _maybe_fail(self):
            raise InternalError("hnsw segment reader: Nothing found on disk")

    kb._col = AlwaysBroken(kb._col)
    kb._reopen = lambda: AlwaysBroken(kb._col._real)
    with pytest.raises(InternalError):
        kb.search("NULL 정렬", top_k=1)


def test_other_errors_not_retried(store):
    s, t, kb = store

    class Bad(BrokenOnce):
        def query(self, **kw):
            raise ValueError("다른 문제")

    called = []
    kb._col = Bad(kb._col)
    kb._reopen = lambda: called.append(1)
    with pytest.raises(ValueError):
        kb.search("NULL 정렬", top_k=1)
    assert called == []


def test_no_reopen_function_means_no_retry(tmp_path):
    kb = KnowledgeBase(tmp_path / "c2", FakeEmbedder())
    kb.add_document([chunk("a.pdf", 0, "정렬 순서와 NULL 값 처리", 1)])
    kb._col = BrokenOnce(kb._col)
    with pytest.raises(InternalError):
        kb.search("NULL", top_k=1)


def test_reconnect_keeps_data_and_other_teachers(store):
    s, t, kb = store
    s._reconnect()
    assert [x.id for x in s.list()] == [t.id]
    assert s.open(t.id).count() == 2
