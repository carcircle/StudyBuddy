"""업로드한 PDF 원본 사본 보관 + '근거 원문 페이지' 그림으로 보여주기.

- 지식베이스(Chroma)에는 글자 조각(청크)만 들어 있어서, 근거가 된 쪽을 원본 그대로 보여주려면 PDF 자체가 필요하다.
  그래서 '선생님에게 저장'할 때 원본을 내 컴퓨터의 data/materials/<선생님 id>/ 에 사본으로 둔다(외부로 나가지 않음).
- 암호가 걸린 PDF는 암호가 걸린 채로 그대로 저장한다(복호화한 사본을 만들지 않는다).
  비밀번호는 매번 묻지 않도록 선생님 폴더의 .passwords.json 에 글자 그대로 기억해 둔다(내 컴퓨터 안, 권한 600).
  암호화가 아니므로 data/ 폴더를 남에게 주면 비밀번호도 같이 넘어간다.
- 근거 청크에 나온 문장은 해당 쪽에서 찾아 형광펜으로 표시한다(찾을 수 있는 만큼만 하는 best-effort).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pymupdf  # PyMuPDF

from .outline import OUTLINE_VERSION, extract_outline_from_path
from .pdf_loader import PasswordRequired, WrongPassword

_TEACHER_RE = re.compile(r"^teacher-[0-9a-f]{8}$")


class MaterialStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, teacher_id: str) -> Path:
        if not _TEACHER_RE.match(teacher_id):
            raise ValueError(f"잘못된 선생님 id: {teacher_id!r}")
        return self.root / teacher_id

    def _file(self, teacher_id: str, name: str) -> Path:
        if not name or name != Path(name).name or name.startswith("."):
            raise ValueError(f"잘못된 파일 이름: {name!r}")  # 경로가 섞인 이름으로 다른 폴더를 건드리지 못하게
        return self._dir(teacher_id) / name

    def save(self, teacher_id: str, name: str, data: bytes) -> None:
        path = self._file(teacher_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        self._forget_outline(teacher_id, name)  # 같은 이름으로 다시 올리면 단원도 새로 뽑는다

    def path(self, teacher_id: str, name: str) -> Path | None:
        try:
            p = self._file(teacher_id, name)
        except ValueError:
            return None
        return p if p.is_file() else None

    def delete(self, teacher_id: str, name: str) -> None:
        try:
            self._file(teacher_id, name).unlink(missing_ok=True)
        except ValueError:
            pass
        self.forget_password(teacher_id, name)
        self._forget_outline(teacher_id, name)

    # ---- 단원(목차) 캐시 (<선생님 폴더>/.outlines.json, {파일명: [단원…]}) — 처음 필요할 때 PDF 에서 뽑아 둔다
    def _outline_file(self, teacher_id: str) -> Path:
        return self._dir(teacher_id) / ".outlines.json"

    def _read_outlines(self, teacher_id: str) -> dict[str, list]:
        try:
            data = json.loads(self._outline_file(teacher_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("_version") != OUTLINE_VERSION:
            return {}  # 예전 규칙으로 뽑은 결과는 쓰지 않고 다시 뽑는다
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, list)}

    def _write_outlines(self, teacher_id: str, data: dict[str, list]) -> None:
        path = self._outline_file(teacher_id)
        if not data:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"_version": OUTLINE_VERSION, **data}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _forget_outline(self, teacher_id: str, name: str) -> None:
        data = self._read_outlines(teacher_id)
        if data.pop(name, None) is not None:
            self._write_outlines(teacher_id, data)

    def outline(self, teacher_id: str, name: str, password: str = "") -> list[dict]:
        """저장된 PDF 의 단원 목록(없으면 처음 한 번 뽑아서 기억). 단원을 못 찾았거나 비밀번호가 안 맞으면 []."""
        path = self.path(teacher_id, name)
        if path is None:
            return []
        cached = self._read_outlines(teacher_id)
        if name in cached:
            return cached[name]
        units = extract_outline_from_path(path, password)
        if units or not needs_password(path):  # 비밀번호 때문에 못 연 경우는 기억하지 않는다(나중에 다시 시도)
            cached[name] = units
            self._write_outlines(teacher_id, cached)
        return units

    # ---- 비밀번호 기억 (파일 하나: <선생님 폴더>/.passwords.json, {파일명: 비밀번호})
    def _pw_file(self, teacher_id: str) -> Path:
        return self._dir(teacher_id) / ".passwords.json"

    def _read_passwords(self, teacher_id: str) -> dict[str, str]:
        try:
            data = json.loads(self._pw_file(teacher_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)} if isinstance(data, dict) else {}

    def _write_passwords(self, teacher_id: str, data: dict[str, str]) -> None:
        path = self._pw_file(teacher_id)
        if not data:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # 만들 때부터 나만 읽을 수 있게
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp.replace(path)

    def save_password(self, teacher_id: str, name: str, password: str) -> None:
        self._file(teacher_id, name)  # 이름 검증
        data = self._read_passwords(teacher_id)
        data[name] = password
        self._write_passwords(teacher_id, data)

    def get_password(self, teacher_id: str, name: str) -> str:
        try:
            self._file(teacher_id, name)
        except ValueError:
            return ""
        return self._read_passwords(teacher_id).get(name, "")

    def forget_password(self, teacher_id: str, name: str) -> None:
        try:
            self._file(teacher_id, name)
        except ValueError:
            return
        data = self._read_passwords(teacher_id)
        if data.pop(name, None) is not None:
            self._write_passwords(teacher_id, data)

    def delete_teacher(self, teacher_id: str) -> None:
        shutil.rmtree(self._dir(teacher_id), ignore_errors=True)


def needs_password(path: str | Path) -> bool:
    with pymupdf.open(str(path)) as doc:
        return bool(doc.needs_pass)


def page_count(path: str | Path, password: str = "") -> int:
    """PDF 전체 쪽수(암호 PDF는 비밀번호 확인 후)."""
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            if not password:
                raise PasswordRequired("암호가 걸린 PDF입니다. 비밀번호를 입력하세요.")
            if not doc.authenticate(password):
                raise WrongPassword("비밀번호가 올바르지 않습니다.")
        return doc.page_count


def _fragments(text: str, max_len: int = 40) -> list[str]:
    """근거 텍스트를 쪽 안에서 찾기 쉬운 짧은 조각들로 나눈다(줄 단위, 긴 줄은 더 잘게)."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 6:
            continue
        if len(line) <= max_len:
            out.append(line)
        else:
            out.extend(line[i : i + max_len].strip() for i in range(0, len(line), max_len) if len(line[i : i + max_len].strip()) >= 6)
    return out[:300]


def render_pages(
    path: str | Path,
    page_start: int,
    page_end: int,
    password: str = "",
    highlight_text: str = "",
    dpi: int = 110,
    max_pages: int = 3,
) -> list[tuple[int, bytes, int]]:
    """[(쪽 번호, PNG 바이트, 형광펜 칠한 곳 수)] — 쪽 범위가 길면 앞의 max_pages 쪽만."""
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            if not password:
                raise PasswordRequired("암호가 걸린 PDF입니다. 비밀번호를 입력하세요.")
            if not doc.authenticate(password):
                raise WrongPassword("비밀번호가 올바르지 않습니다.")
        first = max(1, page_start)
        last = min(page_end, doc.page_count, first + max_pages - 1)
        fragments = _fragments(highlight_text)
        pages = []
        for number in range(first, last + 1):
            page = doc[number - 1]
            marked = 0
            seen: set[tuple[int, ...]] = set()
            for frag in fragments:
                for rect in page.search_for(frag):
                    key = tuple(round(v) for v in rect)
                    if key in seen:
                        continue
                    seen.add(key)
                    page.add_highlight_annot(rect)  # 메모리 상의 쪽에만 칠함(파일은 바뀌지 않음)
                    marked += 1
            pages.append((number, page.get_pixmap(dpi=dpi).tobytes("png"), marked))
        return pages
