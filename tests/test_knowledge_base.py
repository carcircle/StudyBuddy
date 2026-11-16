"""지식베이스(Chroma)·RAG 연결 테스트. 진짜 임베딩 모델(수백 MB)은 쓰지 않고 가짜 임베더로 로직만 검증한다."""
import math

import pytest

from studybuddy.chunker import Chunk
from studybuddy.knowledge_base import Hit, KnowledgeBase
from studybuddy.rag import retrieve, to_citations, to_context


class FakeEmbedder:
    """글자 2개 조합(bigram)을 해시해 벡터를 만든다 → 겹치는 글자가 많을수록 가까워진다(결정적, 모델 불필요)."""

    DIM = 128

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        t = text.replace(" ", "")
        for a, b in zip(t, t[1:]):
            v[(ord(a) * 31 + ord(b)) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def chunk(source, idx, text, p1=1, p2=None):
    return Chunk(
        id=f"{source}::{idx}", text=text, source=source,
        page_start=p1, page_end=p2 or p1, index=idx,
    )


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(tmp_path / "chroma", FakeEmbedder())


NOTE = [
    chunk("db.pdf", 0, "정규화는 데이터 중복을 줄이기 위해 테이블을 분리하는 과정이다", 3),
    chunk("db.pdf", 1, "트랜잭션은 ACID 성질을 만족해야 하며 원자성 일관성 격리성 지속성을 뜻한다", 7, 8),
    chunk("db.pdf", 2, "인덱스는 검색 속도를 높이지만 쓰기 성능은 떨어뜨릴 수 있다", 12),
]


def test_add_and_search_returns_most_similar_first_with_pages(kb):
    assert kb.add_document(NOTE) == 3
    hits = kb.search("트랜잭션의 ACID 성질이 뭐야", top_k=2)
    assert len(hits) == 2
    assert "ACID" in hits[0].text
    assert hits[0].pages == "p.7-8" and hits[0].citation == "db.pdf p.7-8"
    assert hits[0].distance <= hits[1].distance


def test_reupload_replaces_old_chunks_of_same_source(kb):
    kb.add_document(NOTE)
    kb.add_document([chunk("db.pdf", 0, "새 버전 문서의 유일한 청크", 1)])
    assert kb.count() == 1
    assert kb.search("새 버전")[0].text.startswith("새 버전")


def test_sources_listing_filter_and_delete(kb):
    kb.add_document(NOTE)
    kb.add_document([chunk("os.pdf", 0, "프로세스와 스레드의 차이를 설명한다", 2)])
    assert kb.list_sources() == {"db.pdf": 3, "os.pdf": 1}
    only_os = kb.search("정규화", top_k=4, source="os.pdf")
    assert [h.source for h in only_os] == ["os.pdf"]
    kb.delete_source("db.pdf")
    assert kb.list_sources() == {"os.pdf": 1}


def test_empty_kb_and_blank_query_return_no_hits(kb):
    assert kb.search("아무거나") == []
    kb.add_document(NOTE)
    assert kb.search("   ") == []
    assert kb.add_document([]) == 0


def test_top_k_larger_than_stored_is_ok(kb):
    kb.add_document(NOTE)
    assert len(kb.search("정규화", top_k=50)) == 3


def test_knowledge_base_persists_on_disk(tmp_path):
    KnowledgeBase(tmp_path / "c", FakeEmbedder()).add_document(NOTE)
    again = KnowledgeBase(tmp_path / "c", FakeEmbedder())  # 앱을 다시 켠 상황
    assert again.count() == 3


def test_retrieve_filters_by_max_distance(kb):
    kb.add_document(NOTE)
    all_hits = retrieve(kb, "정규화가 뭐야", top_k=3)
    assert len(all_hits) == 3
    strict = retrieve(kb, "정규화가 뭐야", top_k=3, max_distance=all_hits[0].distance)
    assert len(strict) == 1 and "정규화" in strict[0].text


def test_context_and_citations_carry_source_and_pages():
    hits = [Hit("본문", "db.pdf", 3, 3, 0.1234)]
    assert to_context(hits) == ["(출처: db.pdf p.3)\n본문"]
    assert to_citations(hits) == [
        {"citation": "db.pdf p.3", "distance": 0.123, "text": "본문", "source": "db.pdf", "page_start": 3, "page_end": 3}
    ]
