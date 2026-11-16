"""지식베이스 = 청크 + 임베딩을 Chroma(로컬 파일)에 저장하고, 질문과 가까운 청크를 찾는 곳 (5번).

설계는 docs/04_임베딩_저장_구조_설계.md 를 따른다.
  - 저장 위치: PersistentClient(경로)  → 앱을 다시 켜도 유지, 별도 서버 불필요
  - 컬렉션 하나(`studybuddy`)에 모든 문서를 넣고, 메타데이터 `source`(파일명)로 문서를 구분
  - 거리: cosine (작을수록 비슷함)
  - 같은 파일을 다시 올리면 옛 청크를 지우고 새로 저장(내용이 바뀐 파일에 옛 청크가 남는 것 방지)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .chunker import Chunk
from .keyword import BM25, rank_by_score, rrf_fuse

COLLECTION_NAME = "studybuddy"
CANDIDATES = 30  # 의미 검색·키워드 검색이 각각 후보로 올리는 개수(순위를 합쳐 top_k 를 고른다. 후보는 의미 검색 쪽에서 가져온다)
KEYWORD_WEIGHT = 0.5  # 키워드 순위 반영 비율. 118문항 추정에서 0.5 는 순위를 해치지 않고 상위 4개 적중만 늘렸다(docs/09)


def is_stale_index_error(error: Exception) -> bool:
    """앱을 오래 켜 둔 뒤 Chroma 가 디스크 상태와 어긋났을 때 나는 오류인가.
    예: "Error creating hnsw segment reader: Nothing found on disk" (chromadb.errors.InternalError)."""
    text = str(error).lower()
    return type(error).__name__ == "InternalError" or "hnsw" in text or "segment reader" in text


class EmbedderLike(Protocol):  # 테스트에서 가짜 임베더를 끼울 수 있도록
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    page_start: int
    page_end: int
    distance: float  # cosine 거리. 작을수록 질문과 비슷

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return f"p.{self.page_start}"
        return f"p.{self.page_start}-{self.page_end}"

    @property
    def citation(self) -> str:
        return f"{self.source} {self.pages}"


class KnowledgeBase:
    def __init__(self, path: str | Path, embedder: EmbedderLike):
        import chromadb  # 무거운 import 는 실제 사용할 때만

        Path(path).mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=str(path))
        # embedding_function=None: 벡터는 우리가 직접 만들어 넣는다(Chroma 기본 영어 모델 사용 안 함)
        self._col = self._client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    @classmethod
    def from_collection(cls, collection, embedder: EmbedderLike, reopen: Callable | None = None) -> "KnowledgeBase":
        """이미 열려 있는 Chroma 컬렉션을 감싼다 (선생님마다 컬렉션이 하나씩 있다 — teachers.py).
        reopen: 낡은 연결 오류가 났을 때 컬렉션을 새로 열어 돌려주는 함수(없으면 재시도 안 함)."""
        kb = cls.__new__(cls)
        kb._embedder = embedder
        kb._client = None
        kb._col = collection
        kb._reopen = reopen
        return kb

    def _read(self, op: Callable):
        """읽기 작업(op(컬렉션))을 실행한다. Chroma 의 '낡은 연결' 오류면 컬렉션을 새로 열어 딱 한 번만 다시 시도한다."""
        try:
            return op(self._col)
        except Exception as e:
            reopen = getattr(self, "_reopen", None)
            if reopen is None or not is_stale_index_error(e):
                raise
            self._col = reopen()
            return op(self._col)

    # ------------------------------------------------------------ 저장
    def add_document(self, chunks: list[Chunk]) -> int:
        """한 문서의 청크들을 저장한다. 같은 source 의 기존 청크는 먼저 지운다. 저장한 개수를 반환."""
        if not chunks:
            return 0
        self.delete_source(chunks[0].source)
        vectors = self._embedder.embed_passages([c.text for c in chunks])
        self._col.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[c.to_metadata() for c in chunks],
        )
        return len(chunks)

    # ------------------------------------------------------------ 검색
    def search(
        self, query: str, top_k: int = 4, source: str | None = None,
        hybrid: bool = True, keyword_weight: float = KEYWORD_WEIGHT,
    ) -> list[Hit]:
        """질문과 가장 관련 있는 청크를 top_k 개까지 (관련 있는 순서로) 반환.

        hybrid=True: 의미(임베딩) 검색 순위에 키워드(BM25) 검색 순위를 합쳐서(RRF) 고른다.
        hybrid=False: 의미 검색만. Hit.distance 는 어느 쪽이든 질문과의 임베딩 거리(작을수록 비슷).
        """
        total = self.count(source)
        if total == 0 or not query.strip():
            return []
        where = {"source": source} if source else None
        qvec = self._embedder.embed_query(query)
        result = self._read(lambda col: col.query(
            query_embeddings=[qvec],
            n_results=min(max(top_k, CANDIDATES) if hybrid else top_k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        ))
        by_id: dict[str, Hit] = {
            id_: self._to_hit(text, meta, float(dist))
            for id_, text, meta, dist in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        }
        vector_order = list(by_id)
        if not hybrid:
            return [by_id[i] for i in vector_order[:top_k]]

        got = self._read(lambda col: col.get(where=where, include=["documents"]))
        scores = BM25(got["documents"]).scores(query)
        keyword_order = [got["ids"][i] for i in rank_by_score(scores)[:CANDIDATES]]
        fused = rrf_fuse(vector_order, keyword_order, weight=keyword_weight)
        # 키워드로만 올라온 청크(의미 후보 30개 밖)는 합산 점수가 낮아 top_k 에 들 수 없다. 그래도 Hit 가 없는 항목은 건너뛴다.
        return [by_id[i] for i in fused if i in by_id][:top_k]

    @staticmethod
    def _to_hit(text: str, meta: dict, distance: float) -> Hit:
        return Hit(
            text=text, source=meta["source"],
            page_start=int(meta["page_start"]), page_end=int(meta["page_end"]), distance=distance,
        )

    def chunks(self, source: str | None = None) -> list[Hit]:
        """저장된 청크 전부를 문서 순서대로(파일명 → 청크 번호). 검색이 아니라 '목록'이라 distance 는 0. 퀴즈 출제용."""
        got = self._read(lambda col: col.get(
            where={"source": source} if source else None, include=["documents", "metadatas"]
        ))
        items = [
            (m["source"], int(m.get("chunk_index", 0)), Hit(
                text=t, source=m["source"], page_start=int(m["page_start"]), page_end=int(m["page_end"]), distance=0.0,
            ))
            for t, m in zip(got["documents"] or [], got["metadatas"] or [])
        ]
        return [hit for _, _, hit in sorted(items, key=lambda x: (x[0], x[1]))]

    # ------------------------------------------------------------ 관리
    def count(self, source: str | None = None) -> int:
        if source is None:
            return self._read(lambda col: col.count())
        return len(self._read(lambda col: col.get(where={"source": source}, include=[]))["ids"])

    def list_sources(self) -> dict[str, int]:
        """저장된 문서 이름 → 청크 수."""
        metas = self._read(lambda col: col.get(include=["metadatas"]))["metadatas"] or []
        counts: dict[str, int] = {}
        for m in metas:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return dict(sorted(counts.items()))

    def delete_source(self, source: str) -> None:
        self._col.delete(where={"source": source})
