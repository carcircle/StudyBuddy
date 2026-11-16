"""Gemini 호출은 실제로 하지 않고(키·비용 없이) 가짜 클라이언트로 검증한다."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from studybuddy.config import load_settings
from studybuddy.llm import LLMError, TutorLLM, build_user_prompt, to_contents


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeModels:
    def __init__(self, texts=None, error=None):
        self.texts, self.error, self.calls = texts or [], error, []

    def generate_content_stream(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return (SimpleNamespace(text=t) for t in self.texts)


def fake_client(**kw):
    return SimpleNamespace(models=FakeModels(**kw))


def test_build_user_prompt_without_and_with_context():
    assert build_user_prompt("질문") == "질문"
    prompt = build_user_prompt("질문", ["자료A", "자료B"])
    assert "[1] 자료A" in prompt and "[2] 자료B" in prompt and prompt.endswith("질문")


def test_to_contents_maps_roles_and_appends_question():
    history = [{"role": "user", "content": "안녕"}, {"role": "assistant", "content": "반가워"}]
    contents = to_contents("정규화?", history)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[-1].parts[0].text == "정규화?"


def test_stream_answer_yields_chunks_and_uses_model():
    client = fake_client(texts=["정규화는 ", None, "중복을 줄입니다."])
    llm = TutorLLM("key", "test-model", client=client)
    assert "".join(llm.stream_answer("정규화?")) == "정규화는 중복을 줄입니다."
    assert client.models.calls[0]["model"] == "test-model"


def test_empty_response_raises():
    llm = TutorLLM("key", "m", client=fake_client(texts=[None, ""]))
    with pytest.raises(LLMError, match="빈 응답"):
        list(llm.stream_answer("q"))


@pytest.mark.parametrize(
    "code,expected", [(401, "API 키"), (404, "모델"), (429, "한도"), (503, "서버")]
)
def test_api_errors_are_translated(code, expected):
    err = errors.APIError(code, {"error": {"message": "x", "status": "S"}})
    llm = TutorLLM("key", "m", client=fake_client(error=err))
    with pytest.raises(LLMError, match=expected):
        list(llm.stream_answer("q"))


def test_timeout_is_translated():
    llm = TutorLLM("key", "m", client=fake_client(error=TimeoutError("slow")))
    with pytest.raises(LLMError, match="시간"):
        list(llm.stream_answer("q"))


def test_missing_key_raises():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        TutorLLM("", "m")


def test_settings_placeholder_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "여기에_발급받은_키_입력")
    monkeypatch.setenv("GEMINI_MODEL", "")
    s = load_settings()
    assert not s.has_api_key and s.model == "gemini-3.8-flash"


# ------------------------------------------------------------------ 화면 스모크 테스트
def test_app_chat_flow(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(
        TutorLLM, "stream_answer", lambda self, q, history=(), context=None: iter(["테스트 ", "답변"])
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("정규화가 뭐야?").run()
    assert not at.exception
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    assert at.session_state["messages"][1]["content"] == "테스트 답변"


def test_app_shows_error_and_keeps_history_clean(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")

    def boom(self, q, history=(), context=None):
        raise LLMError("한도 초과")
        yield  # pragma: no cover

    monkeypatch.setattr(TutorLLM, "stream_answer", boom)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.chat_input[0].set_value("질문").run()
    assert not at.exception
    assert at.error[0].value == "한도 초과"
    assert at.session_state["messages"] == []


def test_app_does_not_create_kb_folder_when_nothing_saved(monkeypatch, tmp_path):
    """저장한 자료가 없으면 지식베이스 폴더를 만들지 않고, 일반 챗봇처럼 context 없이 답한다."""
    from streamlit.testing.v1 import AppTest

    kb_dir = tmp_path / "chroma"
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setenv("CHROMA_DIR", str(kb_dir))
    seen = {}

    def fake(self, q, history=(), context=None):
        seen["context"] = context
        return iter(["답"])

    monkeypatch.setattr(TutorLLM, "stream_answer", fake)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.chat_input[0].set_value("질문").run()
    assert not at.exception
    assert not kb_dir.exists()
    assert seen["context"] is None


def test_system_prompt_gets_rag_rules_only_with_context():
    client = fake_client(texts=["ok"])
    llm = TutorLLM("key", "m", client=client)
    list(llm.stream_answer("q"))
    list(llm.stream_answer("q", context=["자료"]))
    plain, rag = (c["config"].system_instruction for c in client.models.calls)
    assert "찾지 못했어요" not in plain and "찾지 못했어요" in rag
