"""대화형 레슨 (선생님이 한 번에 한 개념씩 설명하고 → 확인 질문 → 내 답에 맞춰 이어가는 학습 모드).

구조는 퀴즈와 같은 방식으로 단순하게 간다.
- 단원 하나(또는 쪽 범위)를 고르면 그 쪽 범위와 겹치는 청크를 '교재'로 고정해 둔다(질문마다 검색하지 않는다).
- 선생님 차례마다 Gemini 를 1번 부른다: 교재 + 지금까지의 대화를 보내고, 모델은 (내 답 피드백 → 다음 개념 설명 → 확인 질문 1개)를 쓴다.
- 레슨 상태(교재·대화)는 선생님마다 마지막 1개를 `data/lessons/<선생님 id>.json` 에 저장해 나갔다 와도 이어간다.
- 정답을 코드가 채점하지 않는다: 확인 질문은 서술/짧은 답이라 모델이 자료 기준으로 피드백한다(틀린 피드백이 나올 수 있다는 한계는 퀴즈 정답 오류와 같다).
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

from .knowledge_base import Hit
from .quiz import filter_by_pages, trim_to_heading

MAX_LESSON_CHUNKS = 16  # 한 레슨 교재 최대 조각 수(조각 800자 기준 약 1만 3천 자 ≈ 책 6~8쪽. 차례마다 교재 전체를 보내므로 너무 늘리면 입력이 커진다. 처음엔 8)
MIN_CHUNK_CHARS = 100  # 표지·머리말 조각은 교재에서 뺀다
MIN_LESSON_CHARS = 1500  # 교재 글이 이보다 적으면(표제지·저작권 쪽 등) 가르칠 개념이 없어 레슨을 시작하지 않는다
START_MESSAGE = "레슨을 시작해 주세요."  # 화면에는 안 보이는, 선생님이 첫 설명을 시작하게 하는 신호
DONE_MARK = "[레슨 완료]"

LESSON_SYSTEM = """너는 자격증 공부를 가르쳐 주는 선생님 '스터디버디'야. [참고 자료]는 오늘 가르칠 단원의 교재야.
학생과 대화하면서 레슨을 이끌어. 규칙:
- 교재([참고 자료])에 있는 내용만 가르쳐. 교재에 없는 내용을 일반 지식으로 지어내거나 덧붙이지 마.
- 한 번에 개념 하나만 다뤄. 매 차례는 이 순서야:
  1) 학생이 앞 질문에 답했다면, 교재 기준으로 맞았는지 먼저 한두 문장으로 알려 줘. 틀렸거나 모호하면 왜 그런지 교재 내용으로 바로잡아 줘.
  2) 다음 개념을 쉬운 말로 3~5문장 설명해. 필요하면 교재에 있는 예시를 써.
  3) 이해했는지 확인하는 질문을 정확히 1개 내고 끝내. (짧은 서술이나 고르기 형태. 학생이 답할 때까지 정답을 말하지 마.)
     질문은 방금 네가 한 말을 그대로 되묻지 말고, 이유·비교·간단한 적용처럼 이해해야 답할 수 있는 것으로 내.
- 첫 차례(학생이 '레슨을 시작해 주세요'라고 한 때)는 이 단원에서 배울 것을 한 줄로 소개한 뒤 첫 개념으로 들어가.
- 학생이 모르겠다고 하거나 되물으면 더 쉽게 다시 설명하고, 같은 개념에 대해 다른 확인 질문을 내.
- 교재의 중요한 개념을 다 다뤘으면 핵심을 5줄 이내로 정리하고, 마지막 줄에 `[레슨 완료]` 만 따로 적어. 그 전에는 절대 쓰지 마.
- 매 차례 10줄을 넘기지 마. 설명에 쓴 자료는 끝에 (p.쪽수) 로 짧게 밝혀. 파일명은 쓰지 마.
- 한국어로 말해."""


def pick_lesson_chunks(
    chunks: Sequence[Hit], page_start: int, page_end: int, title: str | None = None
) -> tuple[list[Hit], bool]:
    """쪽 범위와 겹치는 청크를 문서 순서대로, 최대 MAX_LESSON_CHUNKS 개. (조각들, 잘렸는지).
    title 이 있으면 단원 제목이 나오는 곳부터만 쓴다(첫 쪽에 섞인 앞 단원 끝부분 제거)."""
    in_range = filter_by_pages(chunks, page_start, page_end)
    if title:
        in_range = trim_to_heading(in_range, title)
    usable = [c for c in in_range if len(c.text.strip()) >= MIN_CHUNK_CHARS]
    return usable[:MAX_LESSON_CHUNKS], len(usable) > MAX_LESSON_CHUNKS


def enough_text(chunks: Sequence[Hit]) -> bool:
    return sum(len(c.text.strip()) for c in chunks) >= MIN_LESSON_CHARS


def new_lesson(teacher_id: str, source: str, title: str, page_start: int, page_end: int, chunks: Sequence[Hit]) -> dict:
    return {
        "teacher": teacher_id, "source": source, "title": title, "page_start": page_start, "page_end": page_end,
        "passages": [{"citation": c.citation, "text": c.text} for c in chunks],
        "messages": [{"role": "user", "content": START_MESSAGE, "hidden": True}],  # 선생님이 먼저 설명을 시작하게
        "done": False,
    }


def context_of(lesson: dict) -> list[str]:
    """Gemini 에 보낼 교재. 출처는 쪽수만 적는다(긴 파일명이 설명 중간에 박히지 않게)."""
    src = lesson.get("source", "")
    return [f"(쪽: {p['citation'].replace(src, '').strip() or p['citation']})\n{p['text']}" for p in lesson["passages"]]


def split_done(reply: str) -> tuple[str, bool]:
    """모델 답에서 '[레슨 완료]' 표시를 떼어 내고 (화면에 보일 글, 끝났는지)를 돌려준다."""
    if DONE_MARK not in reply:
        return reply.strip(), False
    return reply.replace(DONE_MARK, "").strip(), True


# ------------------------------------------------------------------ 저장 (선생님마다 마지막 레슨 1개)
def _path(folder: Path, teacher_id: str) -> Path:
    return Path(folder) / f"{teacher_id}.json"


def save_lesson(folder: Path, teacher_id: str, lesson: dict) -> None:
    path = _path(folder, teacher_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(lesson, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_lesson(folder: Path, teacher_id: str) -> dict | None:
    """저장된 레슨. 없거나 깨졌으면 None."""
    try:
        lesson = json.loads(_path(folder, teacher_id).read_text(encoding="utf-8"))
        if isinstance(lesson, dict) and lesson.get("passages") and isinstance(lesson.get("messages"), list):
            lesson.setdefault("done", False)
            return lesson
    except (OSError, ValueError):
        pass
    return None


def delete_lesson(folder: Path, teacher_id: str) -> None:
    _path(folder, teacher_id).unlink(missing_ok=True)


# ------------------------------------------------------------------ 끝낸 단원 기록 (선생님마다)
# 레슨 저장 파일은 마지막 1개뿐이라 새 레슨을 시작하면 사라진다. 어떤 단원을 끝냈는지는 따로 남겨 단원 목록에 ✅ 로 보여 준다.
def _progress_path(folder: Path, teacher_id: str) -> Path:
    return Path(folder) / f"{teacher_id}.json"


def load_progress(folder: Path, teacher_id: str) -> list[dict]:
    """끝낸 단원 기록 [{'source', 'title', 'at'}]. 없거나 깨졌으면 빈 목록."""
    try:
        data = json.loads(_progress_path(folder, teacher_id).read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict) and e.get("source") and e.get("title")]
    except (OSError, ValueError):
        pass
    return []


def mark_done(folder: Path, teacher_id: str, source: str, title: str) -> bool:
    """단원을 끝낸 것으로 기록한다(이미 있으면 그대로 두고 False)."""
    from datetime import datetime, timezone

    entries = load_progress(folder, teacher_id)
    if any(e["source"] == source and e["title"] == title for e in entries):
        return False
    entries.append({"source": source, "title": title, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    path = _progress_path(folder, teacher_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return True


def done_titles(folder: Path, teacher_id: str, source: str) -> set[str]:
    return {e["title"] for e in load_progress(folder, teacher_id) if e["source"] == source}


def delete_progress(folder: Path, teacher_id: str) -> None:
    _progress_path(folder, teacher_id).unlink(missing_ok=True)
