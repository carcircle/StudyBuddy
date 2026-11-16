"""Gemini API 연동 (7번 챗봇 선생님 - LLM 호출부).

현재 단계(RAG 결합 전): 질문 + 대화 이력만 Gemini 에 보낸다.
RAG 결합(10번) 때는 검색된 청크 텍스트 목록을 `stream_answer(..., context=[...])` 로 넘기기만 하면 된다.
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence

import httpx
from google import genai
from google.genai import errors, types

from .style import style_block

try:  # google-genai 3.x 는 httpx2 를 사용
    import httpx2

    _TIMEOUT_ERRORS = (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException)
except ImportError:  # 구버전 google-genai
    _TIMEOUT_ERRORS = (TimeoutError, httpx.TimeoutException)

SYSTEM_PROMPT = """너는 자격증(정보처리기사, SQLD 등) 공부를 도와주는 학습 도우미 '스터디버디'야.
- 한국어로, 핵심부터 간결하게 설명해. 필요하면 짧은 예시를 들어.
- 확실하지 않은 내용은 아는 척하지 말고 모른다고 말해.
- [참고 자료]가 주어지면 그 내용을 근거로 답하고, 자료에 없는 내용은 자료에 없다고 밝혀."""


NOT_FOUND_PREFIX = "업로드한 자료에서 찾지 못했어요"  # 답이 자료에 없을 때 모델이 답변 맨 앞에 쓰는 말(RAG_RULES 와 같은 문구)


# [참고 자료]가 있을 때만 붙는 규칙: 업로드한 자료만을 근거로 답하게 해서 일반 챗봇과 차별화한다.
RAG_RULES = f"""
[참고 자료 사용 규칙]
- 답변은 [참고 자료]에 있는 내용만을 근거로 해. 자료에 없는 내용을 일반 지식으로 지어내서 채우지 마.
- 질문에 대한 답이 [참고 자료]에 없으면 "{NOT_FOUND_PREFIX}."라고 먼저 말하고, 자료에서 가장 관련 있어 보이는 내용이 있으면 한두 줄로만 알려줘.
- 근거로 쓴 자료는 답변 끝에 (출처: 파일명 p.쪽수) 형태로 짧게 밝혀."""

def chat_system(has_context: bool, style: dict | None = None) -> str:
    """질의응답용 시스템 프롬프트: 기본 + (자료가 있으면) 자료 규칙 + (고른 게 있으면) 설명 스타일."""
    return SYSTEM_PROMPT + (RAG_RULES if has_context else "") + style_block(style)


REQUEST_TIMEOUT_MS = 60_000  # 응답이 이 시간 안에 안 오면 포기하고 오류 표시 (화면이 멈추지 않도록)


class LLMError(Exception):
    """사용자에게 그대로 보여줄 수 있는 한국어 오류 메시지를 담는다."""


def build_user_prompt(question: str, context: Sequence[str] | None = None) -> str:
    """질문 앞에 참고 자료(검색된 청크)를 붙인다. context 가 없으면 질문 그대로."""
    if not context:
        return question
    numbered = "\n\n".join(f"[{i}] {chunk}" for i, chunk in enumerate(context, start=1))
    return f"[참고 자료]\n{numbered}\n\n[질문]\n{question}"


def to_contents(
    question: str,
    history: Sequence[dict],
    context: Sequence[str] | None = None,
) -> list[types.Content]:
    """화면의 대화 이력({'role': 'user'|'assistant', 'content': str})을 Gemini 형식으로 변환."""
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]
    contents.append(
        types.Content(role="user", parts=[types.Part(text=build_user_prompt(question, context))])
    )
    return contents


def _friendly(error: Exception) -> str:
    if isinstance(error, _TIMEOUT_ERRORS):
        return "응답 시간이 초과되었습니다. 잠시 후 다시 시도하거나 .env 의 GEMINI_MODEL 을 다른 모델로 바꿔 보세요."
    if isinstance(error, errors.APIError):
        code = getattr(error, "code", None)
        if code in (401, 403):
            return "API 키가 올바르지 않거나 권한이 없습니다. .env 의 GEMINI_API_KEY 를 확인하세요."
        if code == 404:
            return "모델을 찾을 수 없습니다. .env 의 GEMINI_MODEL 이름을 확인하세요."
        if code == 429:
            return "요청 한도를 초과했습니다. 잠시 후 다시 시도하거나 요금제/한도를 확인하세요."
        if code and code >= 500:
            return "Gemini 서버에 일시적인 문제가 있습니다. 잠시 후 다시 시도하세요."
        return f"Gemini API 오류({code}): {getattr(error, 'message', error)}"
    return f"Gemini 호출 중 오류가 발생했습니다: {error}"


class LLMFormatError(LLMError):
    """모델 응답이 요청한 JSON 형식이 아니다. (API 장애와 달리 한 번 더 시도해 볼 만한 오류)"""


class TutorLLM:
    def __init__(self, api_key: str, model: str, client: genai.Client | None = None):
        if not api_key and client is None:
            raise LLMError(
                "GEMINI_API_KEY 가 설정되지 않았습니다. `.env.example` 을 `.env` 로 복사해 키를 넣으세요."
            )
        self.model = model
        self._client = client or genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        )

    def stream_answer(
        self,
        question: str,
        history: Sequence[dict] = (),
        context: Sequence[str] | None = None,
        system: str | None = None,
    ) -> Iterator[str]:
        """답변을 조각(str)으로 흘려보낸다. 실패하면 LLMError. system 을 주면(레슨 등) 기본 시스템 프롬프트 대신 쓴다."""
        contents = to_contents(question, history, context)
        system = system or SYSTEM_PROMPT + (RAG_RULES if context else "")
        config = types.GenerateContentConfig(system_instruction=system, temperature=0.3)
        produced = False
        try:
            for chunk in self._client.models.generate_content_stream(
                model=self.model, contents=contents, config=config
            ):
                if chunk.text:
                    produced = True
                    yield chunk.text
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(_friendly(e)) from e
        if not produced:
            raise LLMError("모델이 빈 응답을 반환했습니다(안전 필터 등). 질문을 바꿔 다시 시도하세요.")

    def suggest_title(self, question: str, answer: str) -> str:
        """첫 질문·답변을 보고 대화 제목(한국어 20자 이내)을 만든다. 실패하면 LLMError (호출하는 쪽이 기본 제목을 쓴다)."""
        prompt = (
            "아래 질문과 답변의 주제를 한국어 제목으로 줄여 줘. 20자 이내, 따옴표·마침표·설명 없이 제목 한 줄만.\n\n"
            f"[질문]\n{question[:300]}\n\n[답변]\n{answer[:500]}"
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=prompt, config=types.GenerateContentConfig(temperature=0.2)
            )
        except Exception as e:
            raise LLMError(_friendly(e)) from e
        title = " ".join((getattr(resp, "text", "") or "").split()).strip("\"'“”‘’`*#. ")
        if not title:
            raise LLMError("제목을 만들지 못했어요.")
        return title if len(title) <= 24 else title[:24].rstrip() + "…"

    def generate_json(self, prompt: str, system: str | None = None, schema: dict | None = None) -> dict:
        """JSON 객체 하나를 돌려받는 호출(퀴즈 문제 생성용). 형식이 틀리면 LLMFormatError, 그 밖의 실패는 LLMError."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.7,  # 문제가 매번 조금씩 다르게 나오도록 대화보다 높게
            response_mime_type="application/json",
            **({"response_schema": schema} if schema else {}),
        )
        try:
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        except Exception as e:
            raise LLMError(_friendly(e)) from e
        text = (getattr(resp, "text", "") or "").strip()
        if text.startswith("```"):  # 모델이 코드 블록으로 감싸 보낸 경우
            text = text.strip("`").removeprefix("json").strip()
        try:
            data = json.loads(text)
        except ValueError as e:
            raise LLMFormatError("모델이 JSON 형식으로 답하지 않았어요.") from e
        if not isinstance(data, dict):
            raise LLMFormatError("모델 응답이 JSON 객체가 아니에요.")
        return data
