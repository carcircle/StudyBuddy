"""키워드 검색(BM25) + 의미 검색과 합치는 규칙 (근거 조각 선택 개선).

왜 필요한가: 임베딩(의미) 검색은 "NULL 정렬"처럼 용어가 그대로 나오는 질문에서도, 여러 주제가 섞인 청크에 밀릴 수 있다.
키워드 검색은 반대로 용어가 그대로 들어 있는 청크를 정확히 잡는다. 둘의 순위를 합치면(RRF) 서로의 약점을 메운다.

- 추가 모델·설치 없음. 한국어 형태소 분석기 대신 '두 글자씩 끊기(bigram)'를 쓴다 — "정렬하면/정렬은/정렬을"이 모두 "정렬"을 공유한다.
- 청크는 선생님당 수십~수백 개라서 검색할 때마다 즉석에서 인덱스를 만들어도 충분히 빠르다(저장 구조는 그대로).
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[0-9A-Za-z_]+|[가-힣]+")

K1 = 1.5
B = 0.75
RRF_K = 60  # 순위 합치기 상수(클수록 순위 차이를 덜 민감하게 반영). 표준값


def tokenize(text: str) -> list[str]:
    """영문·숫자는 단어 그대로(소문자), 한글은 두 글자씩 겹쳐 끊는다. 한 글자짜리 한글은 그대로 둔다."""
    tokens: list[str] = []
    for m in _TOKEN.finditer(text.lower()):
        w = m.group()
        if "가" <= w[0] <= "힣":
            if len(w) == 1:
                tokens.append(w)
            else:
                tokens.extend(w[i:i + 2] for i in range(len(w) - 1))
        else:
            tokens.append(w)
    return tokens


class BM25:
    def __init__(self, texts: list[str]):
        self._tfs = [Counter(tokenize(t)) for t in texts]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        n = len(texts)
        self._avg = (sum(self._lens) / n) if n else 0.0
        df: Counter = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        self._idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        """청크마다 질문과의 키워드 점수(클수록 관련). 겹치는 단어가 없으면 0."""
        q = set(tokenize(query))
        out = []
        for tf, ln in zip(self._tfs, self._lens):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self._idf[w] * f * (K1 + 1) / (f + K1 * (1 - B + B * ln / (self._avg or 1)))
            out.append(s)
        return out


def rank_by_score(scores: list[float]) -> list[int]:
    """점수가 0보다 큰 항목의 번호를 점수 높은 순으로. 동점은 번호가 작은 쪽 먼저(결과가 항상 같게)."""
    return [i for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)) if scores[i] > 0]


def rrf_fuse(vector_order: list, keyword_order: list, weight: float = 1.0, k: int = RRF_K) -> list:
    """두 순위(항목 목록, 앞쪽일수록 좋음)를 RRF 로 합친다. 점수 = 1/(k+의미순위) + weight/(k+키워드순위).

    어느 한쪽에만 있는 항목도 그쪽 점수만으로 후보가 된다. 동점이면 의미 검색 순위가 앞선 쪽.
    """
    score: dict = {}
    first_seen: dict = {}
    for r, item in enumerate(vector_order, start=1):
        score[item] = score.get(item, 0.0) + 1.0 / (k + r)
        first_seen.setdefault(item, r)
    for r, item in enumerate(keyword_order, start=1):
        score[item] = score.get(item, 0.0) + weight / (k + r)
        first_seen.setdefault(item, len(vector_order) + r)
    return sorted(score, key=lambda x: (-score[x], first_seen[x]))
