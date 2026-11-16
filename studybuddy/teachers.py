"""선생님 = 이름 + 자료 묶음.  선생님 하나는 Chroma 컬렉션 하나(= 지식베이스 하나)다.

- 'SQLD 선생님', '정보처리기사 선생님'처럼 만들어 두면 자료가 서로 섞이지 않는다.
- 컬렉션은 Chroma 폴더(data/chroma/)에 저장되므로 앱을 껐다 켜도 선생님과 자료가 그대로 남는다.
- Chroma 컬렉션 이름은 영문/숫자만 가능해서, 내부 ID(`teacher-xxxxxxxx`)로 만들고
  사용자가 보는 한글 이름은 컬렉션 메타데이터(`teacher_name`)에 저장한다.
- 모델을 새로 만들거나 학습시키는 것이 아니다. 선생님은 '어느 자료 묶음으로 검색할지'를 고르는 단위일 뿐이다.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .knowledge_base import EmbedderLike, KnowledgeBase

PREFIX = "teacher-"
MAX_NAME_LEN = 30


class TeacherError(ValueError):
    """사용자에게 그대로 보여줄 수 있는 한국어 메시지를 담는다."""


@dataclass(frozen=True)
class Teacher:
    id: str
    name: str
    created_at: str


class TeacherStore:
    def __init__(self, path: str | Path, embedder: EmbedderLike):
        import chromadb  # 무거운 import 는 실제 사용할 때만

        Path(path).mkdir(parents=True, exist_ok=True)
        self._path = str(path)
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=self._path)

    def _reconnect(self) -> None:
        """Chroma 연결을 새로 연다. 앱을 오래 켜 두면 연결이 디스크 상태와 어긋나는 일이 있어서(낡은 연결 오류) 재시도에 쓴다.
        같은 경로의 연결은 Chroma 안에서 공유·캐시되므로 캐시를 먼저 비워야 정말 새로 열린다."""
        import chromadb
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        self._client = chromadb.PersistentClient(path=self._path)

    @staticmethod
    def _to_teacher(collection) -> Teacher:
        meta = collection.metadata or {}
        return Teacher(
            id=collection.name,
            name=meta.get("teacher_name", collection.name),
            created_at=meta.get("created_at", ""),
        )

    def list(self) -> list[Teacher]:
        """만든 순서대로."""
        teachers = [self._to_teacher(c) for c in self._client.list_collections() if c.name.startswith(PREFIX)]
        return sorted(teachers, key=lambda t: t.created_at)

    def create(self, name: str) -> Teacher:
        name = " ".join(name.split())  # 앞뒤·중복 공백 정리
        if not name:
            raise TeacherError("선생님 이름을 입력하세요.")
        if len(name) > MAX_NAME_LEN:
            raise TeacherError(f"이름은 {MAX_NAME_LEN}자 이하로 입력하세요.")
        if any(t.name.casefold() == name.casefold() for t in self.list()):
            raise TeacherError(f"'{name}' 선생님이 이미 있어요.")
        teacher_id = PREFIX + uuid.uuid4().hex[:8]
        created = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        self._client.create_collection(
            teacher_id,
            metadata={"hnsw:space": "cosine", "teacher_name": name, "created_at": created},
            embedding_function=None,  # 벡터는 우리가 직접 만들어 넣는다
        )
        return Teacher(id=teacher_id, name=name, created_at=created)

    def open(self, teacher_id: str) -> KnowledgeBase:
        """선생님의 지식베이스(자료 저장·검색)를 연다. 없는 선생님이면 TeacherError."""
        if not teacher_id.startswith(PREFIX):
            raise TeacherError("알 수 없는 선생님입니다.")
        try:
            collection = self._client.get_collection(teacher_id, embedding_function=None)
        except Exception as e:
            raise TeacherError("선생님을 찾을 수 없어요. (이미 삭제됐을 수 있어요)") from e

        def reopen():  # 낡은 연결 오류가 났을 때 KnowledgeBase 가 부른다
            self._reconnect()
            return self._client.get_collection(teacher_id, embedding_function=None)

        return KnowledgeBase.from_collection(collection, self._embedder, reopen=reopen)

    def delete(self, teacher_id: str) -> None:
        """선생님과 그 선생님의 자료를 모두 삭제."""
        if teacher_id.startswith(PREFIX):
            self._client.delete_collection(teacher_id)
