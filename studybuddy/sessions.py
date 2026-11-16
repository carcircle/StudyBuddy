"""대화 세션 저장 (ChatGPT처럼 선생님마다 여러 대화를 만들고, 나중에 돌아와 이어서 할 수 있게).

- 세션 하나 = JSON 파일 하나: data/chats/<선생님 id 또는 general>/<세션 id>.json
- 한 세션 안의 대화(질문/답변/근거)가 모두 들어 있어서, 불러오면 그 세션의 맥락(대화 이력)이 그대로 복원된다.
  → Gemini 에 이 이력을 같이 보내므로 "그거 더 자세히" 같은 후속 질문이 통한다.
- 선생님을 지우면 그 선생님의 세션도 같이 지운다.
- 경로에 쓰이는 id 는 형식을 검사해서 `../` 같은 값으로 다른 폴더를 건드리지 못하게 한다.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

GENERAL = "general"  # 선생님 없이 쓰는 일반 대화의 키
_KEY_RE = re.compile(r"^(general|teacher-[0-9a-f]{8})$")
_SESSION_RE = re.compile(r"^[0-9a-f]{12}$")
TITLE_LEN = 24
MAX_TITLE_LEN = 60


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def make_title(first_question: str) -> str:
    text = " ".join(first_question.split())
    return text if len(text) <= TITLE_LEN else text[:TITLE_LEN].rstrip() + "…"


@dataclass
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict] = field(default_factory=list)


class ChatStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ------------------------------------------------------------ 내부
    def _dir(self, key: str) -> Path:
        if not _KEY_RE.match(key):
            raise ValueError(f"잘못된 대화 보관 키: {key!r}")
        return self.root / key

    def _path(self, key: str, session_id: str) -> Path:
        if not _SESSION_RE.match(session_id):
            raise ValueError(f"잘못된 세션 id: {session_id!r}")
        return self._dir(key) / f"{session_id}.json"

    @staticmethod
    def _read(path: Path) -> Session | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return Session(
                id=raw["id"], title=raw["title"], created_at=raw["created_at"],
                updated_at=raw["updated_at"], messages=list(raw.get("messages", [])),
            )
        except (OSError, ValueError, KeyError):  # 깨진 파일은 없는 것처럼 건너뜀
            return None

    # ------------------------------------------------------------ 공개
    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]

    def save(self, key: str, session: Session) -> None:
        """세션을 저장(없으면 만들고, 있으면 덮어씀). 쓰다 끊겨도 파일이 깨지지 않게 임시 파일에 쓴 뒤 교체."""
        path = self._path(key, session.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        session.updated_at = _now()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "id": session.id, "title": session.title, "created_at": session.created_at,
                    "updated_at": session.updated_at, "messages": session.messages,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(path)

    def load(self, key: str, session_id: str) -> Session | None:
        path = self._path(key, session_id)
        return self._read(path) if path.exists() else None

    def list(self, key: str) -> list[Session]:
        """최근에 대화한 순서."""
        folder = self._dir(key)
        if not folder.exists():
            return []
        sessions = [s for p in folder.glob("*.json") if (s := self._read(p))]
        return sorted(sessions, key=lambda s: s.updated_at, reverse=True)

    def rename(self, key: str, session_id: str, title: str) -> bool:
        """대화 제목을 바꾼다. 빈 제목이면 바꾸지 않는다. 대화의 '최근 시각'(정렬 기준)은 그대로 둔다."""
        title = " ".join(title.split())
        session = self.load(key, session_id)
        if not title or session is None:
            return False
        session.title = title if len(title) <= MAX_TITLE_LEN else title[:MAX_TITLE_LEN].rstrip() + "…"
        keep = session.updated_at
        self.save(key, session)
        path = self._path(key, session_id)  # save() 가 updated_at 을 지금으로 바꾸므로 되돌린다
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["updated_at"] = keep
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return True

    def search(self, key: str, query: str, limit: int = 20) -> list[tuple[Session, str]]:
        """제목이나 대화 내용에 query 가 들어 있는 대화(최근순)와 보여줄 한 줄 발췌. 대소문자는 구분하지 않는다."""
        needle = " ".join(query.split()).lower()
        if not needle:
            return []
        found: list[tuple[Session, str]] = []
        for sess in self.list(key):
            if needle in sess.title.lower():
                found.append((sess, ""))
            else:
                for m in sess.messages:
                    text = " ".join(str(m.get("content", "")).split())
                    at = text.lower().find(needle)
                    if at >= 0:
                        lo, hi = max(0, at - 14), at + len(needle) + 24
                        found.append((sess, ("…" if lo else "") + text[lo:hi] + ("…" if hi < len(text) else "")))
                        break
            if len(found) >= limit:
                break
        return found

    def delete(self, key: str, session_id: str) -> None:
        self._path(key, session_id).unlink(missing_ok=True)

    def delete_all(self, key: str) -> None:
        folder = self._dir(key)
        if folder.exists():
            for p in folder.glob("*.json"):
                p.unlink(missing_ok=True)
            try:
                folder.rmdir()
            except OSError:
                pass

    def new_session(self, first_question: str) -> Session:
        now = _now()
        return Session(
            id=self.new_id(), title=make_title(first_question), created_at=now, updated_at=now, messages=[]
        )
