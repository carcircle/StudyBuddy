"""RAG 결합 (10번의 핵심): 질문 → 지식베이스 검색 → LLM 에 줄 참고 자료 만들기.

llm.py 는 검색을 모르고, knowledge_base.py 는 LLM 을 모른다. 둘 사이를 잇는 얇은 함수만 여기에 둔다.
"""
from __future__ import annotations

from .knowledge_base import Hit, KnowledgeBase
from .llm import NOT_FOUND_PREFIX


SHORT_QUESTION = 20  # 이 글자 수보다 짧은 질문은 '그거', '왜?' 같은 후속 질문일 가능성이 큼


def build_search_query(question: str, history: list[dict]) -> str:
    """검색에 쓸 문장. 후속 질문("그건 왜?")은 그 자체로는 뜻이 없어서 바로 앞 질문을 붙여서 검색한다.

    간단한 규칙이라 완벽하지 않다(질문이 짧은데 주제를 바꾸면 앞 질문이 섞임). 필요하면 LLM 으로 질문을 다시 쓰는 방식으로 확장.
    """
    if len(question.strip()) < SHORT_QUESTION:
        for m in reversed(history):
            if m["role"] == "user":
                return f"{m['content']} {question}"
    return question


def retrieve(
    kb: KnowledgeBase, question: str, top_k: int = 4, max_distance: float = 0.0, hybrid: bool = True
) -> list[Hit]:
    """질문과 관련 있는 청크를 가져온다(의미+키워드 검색 합치기, hybrid=False 면 의미 검색만). max_distance > 0 이면 너무 먼 청크는 버린다."""
    hits = kb.search(question, top_k=top_k, hybrid=hybrid)
    if max_distance > 0:
        hits = [h for h in hits if h.distance <= max_distance]
    return hits


def to_context(hits: list[Hit]) -> list[str]:
    """llm.stream_answer(context=...) 에 넘길 참고 자료 문자열 목록. 출처를 같이 적어 모델이 근거를 알 수 있게 한다."""
    return [f"(출처: {h.citation})\n{h.text}" for h in hits]


def to_citations(hits: list[Hit]) -> list[dict]:
    """화면의 '근거' 표시에 쓸 가벼운 dict 목록 (대화 이력에 같이 저장하기 좋은 형태)."""
    return [
        {
            "citation": h.citation, "distance": round(h.distance, 3), "text": h.text,
            "source": h.source, "page_start": h.page_start, "page_end": h.page_end,  # 원문 페이지 보기용
        }
        for h in hits
    ]


def is_not_found(answer: str) -> bool:
    """모델이 '자료에서 찾지 못했어요'로 답을 시작했는가. 그렇다면 같이 찾아 둔 근거 조각은 답과 상관없는 것들이라
    '근거'로 보여주지 않는다(엉뚱한 쪽이 근거처럼 붙는 것 방지)."""
    return answer.lstrip().startswith(NOT_FOUND_PREFIX)
