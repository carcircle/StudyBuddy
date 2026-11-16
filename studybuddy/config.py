"""설정 로딩. 비밀값(API 키)은 코드에 쓰지 않고 로컬 `.env` 에서만 읽는다."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_CHUNK_MAX_CHARS = 800
DEFAULT_CHUNK_OVERLAP = 100
# 임베딩 모델: Qwen3-Embedding-4B (2026-11-12 SQLD·ADsP·빅분기 118문항 비교에서 가장 정확, docs/09).
# 모델 파일 약 8GB, 실행 중 약 9GB 메모리를 쓴다. 가벼운 모델로 되돌리려면 .env 의 EMBEDDING_MODEL 로 교체
# (다른 모델로 바꾸면 저장된 자료를 다시 저장해야 한다: python -m studybuddy.reembed)
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_TOP_K = 4
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma"


@dataclass(frozen=True)
class Settings:
    api_key: str  # 비어 있으면 키 미설정
    model: str
    chunk_max_chars: int
    chunk_overlap: int
    embedding_model: str
    top_k: int  # 질문 하나에 가져올 근거 청크 개수
    max_distance: float  # 이 값보다 먼(덜 비슷한) 청크는 근거에서 제외. 0 이하면 사용 안 함
    hybrid_search: bool  # 의미 검색에 키워드 검색 순위를 합칠지(기본 켬). .env 의 HYBRID_SEARCH=0 으로 끈다
    chroma_dir: Path

    @property
    def chats_dir(self) -> Path:
        """대화 세션 저장 폴더. Chroma 폴더와 같은 곳(data/) 아래에 둔다."""
        return self.chroma_dir.parent / "chats"

    @property
    def quizzes_dir(self) -> Path:
        """선생님별 마지막 퀴즈(문제·내 답·채점)를 저장하는 폴더. 다시 들어와도 이어 볼 수 있게. data/ 아래."""
        return self.chroma_dir.parent / "quizzes"

    @property
    def lessons_dir(self) -> Path:
        """선생님별 마지막 레슨(교재·대화)을 저장하는 폴더. data/ 아래."""
        return self.chroma_dir.parent / "lessons"

    @property
    def teacher_settings_dir(self) -> Path:
        """선생님별 설정(설명 스타일 등)을 저장하는 폴더. data/ 아래."""
        return self.chroma_dir.parent / "teacher_settings"

    @property
    def quiz_history_dir(self) -> Path:
        """선생님별 퀴즈 점수 기록을 저장하는 폴더. data/ 아래."""
        return self.chroma_dir.parent / "quiz_history"

    @property
    def lesson_progress_dir(self) -> Path:
        """선생님별로 끝낸 레슨 단원 기록 폴더. data/ 아래."""
        return self.chroma_dir.parent / "lesson_progress"

    @property
    def materials_dir(self) -> Path:
        """업로드한 PDF 원본 사본 저장 폴더(근거 원문 보기용). Chroma 폴더와 같은 data/ 아래."""
        return self.chroma_dir.parent / "materials"

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def load_settings() -> Settings:
    """호출할 때마다 환경변수를 읽는다(.env 수정 후 재실행 없이도 테스트하기 쉽게)."""
    load_dotenv(BASE_DIR / ".env", override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    # .env.example 의 안내 문구를 그대로 둔 경우는 '키 없음'으로 취급
    if key.startswith("여기에"):
        key = ""
    return Settings(
        api_key=key,
        model=os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
        chunk_max_chars=_int_env("CHUNK_MAX_CHARS", DEFAULT_CHUNK_MAX_CHARS),
        chunk_overlap=_int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
        top_k=max(1, _int_env("TOP_K", DEFAULT_TOP_K)),
        max_distance=_float_env("MAX_DISTANCE", 0.0),
        hybrid_search=os.getenv("HYBRID_SEARCH", "").strip().lower() not in ("0", "false", "off", "no"),
        chroma_dir=Path(os.getenv("CHROMA_DIR", "").strip() or DEFAULT_CHROMA_DIR),
    )
