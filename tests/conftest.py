import sys
from pathlib import Path

import pytest

# 프로젝트 루트를 import 경로에 추가 (pytest 를 어디서 실행해도 `studybuddy` 를 찾도록)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    """모든 테스트가 임시 폴더에 저장하도록 한다 (실제 data/chroma, data/chats 를 건드리지 않음)."""
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "data" / "chroma"))


@pytest.fixture(autouse=True)
def _no_title_api_call(request, monkeypatch):
    """대화 제목 요약은 Gemini 를 부르므로, 화면 테스트에서는 건너뛴다(제목 테스트만 진짜 함수를 쓴다)."""
    if request.node.name.startswith("test_suggest_title"):
        return
    from studybuddy.llm import LLMError, TutorLLM

    def _skip(self, question, answer):
        raise LLMError("tests: 제목 요약 호출 안 함")

    monkeypatch.setattr(TutorLLM, "suggest_title", _skip)
