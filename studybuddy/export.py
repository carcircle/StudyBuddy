"""대화·레슨을 마크다운 글로 내보낸다(화면의 '내보내기' 버튼이 이 글을 파일로 내려받게 한다).

화면(Streamlit)과 무관한 순수 함수라 테스트하기 쉽다.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

_BAD_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def safe_filename(name: str, default: str = "내보내기", limit: int = 40) -> str:
    """파일 이름으로 못 쓰는 글자를 빼고 길이를 줄인다."""
    cleaned = _BAD_FILENAME.sub(" ", name or "")
    cleaned = " ".join(cleaned.split()).strip(" .")
    return cleaned[:limit].rstrip(" .") or default


def _citation_line(c: dict) -> str:
    text = c.get("citation") or c.get("source") or ""
    return f"- {text}".rstrip()


def chat_markdown(teacher_name: str | None, title: str, messages: Sequence[dict]) -> str:
    """대화 한 개를 마크다운으로. 답변의 근거(파일·쪽)는 답변 아래에 목록으로 붙는다."""
    lines = [f"# {title or '대화'}"]
    if teacher_name:
        lines.append(f"\n선생님: {teacher_name}")
    for m in messages:
        who = "🧑‍🎓 나" if m.get("role") == "user" else "👩‍🏫 선생님"
        lines.append(f"\n## {who}\n\n{str(m.get('content', '')).strip()}")
        cites = [c for c in (m.get("citations") or []) if isinstance(c, dict)]
        if cites:
            lines.append("\n근거:\n" + "\n".join(_citation_line(c) for c in cites))
    return "\n".join(lines).strip() + "\n"


def lesson_markdown(lesson: dict, teacher_name: str | None = None) -> str:
    """레슨 한 개를 마크다운으로(화면에 안 보이는 시작 신호 메시지는 뺀다)."""
    lines = [f"# 레슨 · {lesson.get('title', '')}"]
    src = lesson.get("source")
    if src:
        lines.append(f"\n자료: {src} p.{lesson.get('page_start', '?')}-{lesson.get('page_end', '?')}")
    if teacher_name:
        lines.append(f"선생님: {teacher_name}")
    if lesson.get("done"):
        lines.append("상태: 레슨 완료")
    for m in lesson.get("messages", []):
        if m.get("hidden"):
            continue
        who = "🧑‍🎓 나" if m.get("role") == "user" else "👩‍🏫 선생님"
        lines.append(f"\n## {who}\n\n{str(m.get('content', '')).strip()}")
    return "\n".join(lines).strip() + "\n"
