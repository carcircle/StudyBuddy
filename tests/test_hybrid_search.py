"""키워드(BM25) 검색 + 의미 검색 합치기 테스트. 임베딩 모델 없이, 순위를 직접 정한 가짜 임베더를 쓴다."""
import math

import pytest

from studybuddy.chunker import Chunk
from studybuddy.keyword import BM25, rank_by_score, rrf_fuse, tokenize
from studybuddy.knowledge_base import KnowledgeBase
from studybuddy.rag import retrieve


def test_tokenize_korean_bigrams_and_ascii_words():
    assert tokenize("정렬하면") == ["정렬", "렬하", "하면"]
    assert tokenize("NULL 값 정렬") == ["null", "값", "정렬"]  # 영문은 소문자 단어, 한 글자 한글은 그대로
    assert set(tokenize("정렬은")) & set(tokenize("정렬을")) == {"정렬"}  # 조사만 달라도 '정렬'은 공유


def test_bm25_prefers_chunk_with_the_term_and_zero_without():
    chunks = ["ROLLUP 은 소계를 만든다", "인덱스는 검색 속도를 높인다", "정규화는 중복을 줄인다"]
    scores = BM25(chunks).scores("ROLLUP 이 뭐야")
    assert scores[0] > 0 and scores[1] == 0 and scores[2] == 0
    assert rank_by_score(scores) == [0]
    assert rank_by_score([0.0, 0.0]) == []
    assert rank_by_score([1.0, 1.0, 2.0]) == [2, 0, 1]  # 동점은 번호 순


def test_rrf_fuse_rewards_agreement_and_keeps_one_sided_items():
    fused = rrf_fuse(["a", "b", "c"], ["c", "x"], weight=1.0)
    assert fused[0] == "c"  # 양쪽에 있는 항목이 앞선다
    assert set(fused) == {"a", "b", "c", "x"}
    assert rrf_fuse(["a", "b"], [], weight=1.0) == ["a", "b"]  # 키워드 결과가 없으면 의미 검색 순서 그대로
    assert rrf_fuse(["a", "b"], ["b", "a"], weight=1.0) == ["a", "b"]  # 동점이면 의미 검색 순위가 앞선 쪽


class RankedEmbedder:
    """청크 i 는 질문과의 거리가 i 에 비례해 커지도록(의미 검색 순위 = i+1) 벡터를 직접 정한다."""

    def __init__(self):
        self._by_text: dict[str, list[float]] = {}

    def embed_passages(self, texts):
        out = []
        for t in texts:
            i = int(t.split("#")[1].split()[0])
            out.append([math.cos(i * 0.01), math.sin(i * 0.01)])
            self._by_text[t] = out[-1]
        return out

    def embed_query(self, text):
        return [1.0, 0.0]


def _chunks(n=40, special=None):
    texts = {i: f"일반 내용 #{i} 입니다" for i in range(n)}
    texts.update(special or {})
    return [
        Chunk(id=f"x.pdf::{i}", text=t, source="x.pdf", page_start=i + 1, page_end=i + 1, index=i)
        for i, t in texts.items()
    ]


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(tmp_path / "chroma", RankedEmbedder())


def test_keyword_rescues_chunk_that_semantic_search_ranks_tenth(kb):
    kb.add_document(_chunks(special={9: "ROLLUP #9 은 소계를 만드는 함수다"}))  # 의미 순위 10위
    assert 9 not in [h.page_start - 1 for h in kb.search("ROLLUP", top_k=4, hybrid=False)]
    hits = kb.search("ROLLUP", top_k=4)
    assert hits[0].page_start == 10  # 키워드까지 맞는 청크가 1위로 올라온다
    assert [h.page_start for h in hits[1:]] == [1, 2, 3]  # 나머지는 의미 검색 순서 그대로


def test_hybrid_distance_is_still_the_embedding_distance(kb):
    kb.add_document(_chunks(special={9: "ROLLUP #9 은 소계를 만드는 함수다"}))
    hit = kb.search("ROLLUP", top_k=4)[0]
    assert hit.distance == pytest.approx(1 - math.cos(0.09), abs=1e-6)


def test_no_keyword_overlap_keeps_semantic_order_and_off_switch(kb):
    kb.add_document(_chunks())
    assert [h.page_start for h in kb.search("전혀 다른 말 qqqq", top_k=3)] == [1, 2, 3]
    kb.add_document(_chunks(special={9: "ROLLUP #9 은 소계를 만드는 함수다"}))
    assert kb.search("ROLLUP", top_k=4, hybrid=False)[0].page_start == 1
    assert retrieve(kb, "ROLLUP", top_k=4, hybrid=False)[0].page_start == 1
    assert retrieve(kb, "ROLLUP", top_k=4)[0].page_start == 10


def test_keyword_only_chunk_far_from_semantic_candidates_does_not_crash(kb):
    kb.add_document(_chunks(special={35: "ROLLUP #35 은 소계를 만드는 함수다"}))  # 의미 후보(30개) 밖
    hits = kb.search("ROLLUP", top_k=4)
    assert len(hits) == 4 and [h.page_start for h in hits] == [1, 2, 3, 4]  # 약한 키워드 가중치로는 끌어올리지 않음
