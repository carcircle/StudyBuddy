"""학습 퀴즈 (8번 설계 → 9번 구현). 설계: docs/08_퀴즈_생성_채점_설계.md

흐름: 청크 N개 고르기 → 청크마다 Gemini 로 객관식 1문제(JSON) → 코드로 검증 → 보기 섞기 → 풀이 → **코드로** 채점.
- 정답 번호·출처(파일명·쪽)는 LLM 이 아니라 코드가 관리한다(출처를 지어내지 못하게).
- 채점은 번호 비교라 LLM 을 부르지 않는다(비용 0, 결과가 항상 같음).
"""
from __future__ import annotations

import json
import os
import random
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .knowledge_base import Hit
from .llm import LLMError, LLMFormatError, TutorLLM

MIN_PASSAGE_CHARS = 200  # 이보다 짧은 청크(표지·목차·머리말 조각)는 문제를 만들기 어려워 출제 후보에서 뺀다
CHOICES = 4
MAX_RETRY = 1  # 형식이 틀렸을 때 같은 청크로 한 번 더 시도
MAX_PARALLEL = 4  # 문제를 동시에 만들 최대 개수(너무 크면 Gemini 호출 한도(429)에 걸린다)

# 난이도 → (화면 이름, 프롬프트에 덧붙일 문구). '보통'은 덧붙이지 않아 예전과 같다.
DEFAULT_DIFFICULTY = "normal"
DIFFICULTIES: dict[str, tuple[str, str]] = {
    "easy": (
        "쉬움",
        "난이도: 쉬움. 자료에 직접 적힌 정의·용어·기본 사실을 그대로 확인하는 문제로 내. "
        "오답 보기는 정답과 뚜렷이 달라서, 자료를 읽었다면 쉽게 가려낼 수 있게 해.",
    ),
    DEFAULT_DIFFICULTY: ("보통", ""),
    "hard": (
        "어려움",
        "난이도: 어려움. 비슷한 개념의 차이를 구분하거나 자료의 여러 문장을 종합해야 풀리는 문제로 내. "
        "오답 보기는 정답과 비슷하고 헷갈리기 쉬운 내용으로 만들되, 자료로는 분명히 틀렸다고 판단할 수 있어야 해.",
    ),
}

SYSTEM_PROMPT = """너는 자격증(정보처리기사, SQLD 등) 시험 문제를 만드는 출제자야.
아래 [자료]에 적힌 내용만 근거로 객관식(4지선다) 문제 1개를 만들어.
- 자료에 없는 내용은 묻지 마. 학습 내용이 아닌 부분(표지·목차·머리말)이면 자료 안에서 가장 중요한 개념 하나를 골라.
- 정답은 정확히 1개. 나머지 3개는 그럴듯하지만 자료 기준으로 분명히 틀린 보기로 만들어.
- '모두 맞음', '해당 없음' 같은 보기는 쓰지 마. 보기 4개는 서로 달라야 해.
- 정답과 해설은 [자료]의 문장으로 직접 확인되는 내용이어야 해. 자료에 없는 사실·수치·예외를 정답 근거로 쓰지 마.
- 오답 보기도 자료만으로 틀렸다고 판단할 수 있어야 해. 자료로 맞고 틀림을 가릴 수 없는 보기는 쓰지 마.
- 문제 문장에 무엇에 대한 질문인지(주제·용어)를 직접 써. '제시된 자료에서', '위 내용에 따르면', '다음 중 설명으로 옳은 것은?'처럼 주제 없이 자료를 가리키기만 하는 문장은 쓰지 마. 문제만 봐도 어떤 개념을 묻는지 알 수 있어야 해.
- 해설(explanation)은 정답이 왜 맞는지 자료 내용을 근거로 2~3문장으로 써.
- 해설과 choice_notes 에는 '1번', '③번' 같은 보기 번호를 쓰지 마. 보기 순서가 화면에서 바뀔 수 있으니 보기 내용을 직접 가리켜.
- choice_notes 는 보기 4개와 같은 순서로, 보기마다 한 문장씩 써. 정답 보기는 왜 맞는지, 오답 보기는 왜 틀렸는지(어떤 내용과 달라서 틀린지)를 자료 기준으로 써. 자료에 없는 사실로 설명하지 마.
- 한국어로 쓰고, JSON 한 개만 출력해."""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "question": {"type": "STRING"},
        "choices": {"type": "ARRAY", "items": {"type": "STRING"}},
        "answer_index": {"type": "INTEGER"},
        "explanation": {"type": "STRING"},
        "choice_notes": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["question", "choices", "answer_index", "explanation"],
}


def quiz_system(difficulty: str = DEFAULT_DIFFICULTY, style: str = "") -> str:
    """출제 시스템 프롬프트: 기본 규칙 + 난이도 + (있으면) 설명 스타일 문구(style.style_block 의 결과)."""
    hint = DIFFICULTIES.get(difficulty, DIFFICULTIES[DEFAULT_DIFFICULTY])[1]
    return SYSTEM_PROMPT + (f"\n- {hint}" if hint else "") + style


@dataclass(frozen=True)
class Question:
    question: str
    choices: tuple[str, ...]
    answer_index: int
    explanation: str
    source: str  # 근거 청크의 파일명 (코드가 채움)
    page_start: int
    page_end: int
    passage: str  # 문제를 만든 근거 청크 원문 (원문 보기에서 형광펜으로 쓴다)
    choice_notes: tuple[str, ...] = ()  # 보기마다 한 줄 해설(왜 맞고 왜 틀린지). 보기와 같은 순서. 모델이 안 주면 비어 있다

    @property
    def pages(self) -> str:
        return f"p.{self.page_start}" if self.page_start == self.page_end else f"p.{self.page_start}-{self.page_end}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["choices"] = list(self.choices)
        d["choice_notes"] = list(self.choice_notes)
        return d


@dataclass(frozen=True)
class Result:
    score: int
    total: int
    correct: tuple[bool, ...]


def pick_passages(chunks: Sequence[Hit], n: int, rng: random.Random | None = None) -> list[Hit]:
    """문제를 낼 청크 n 개. 문서 순서대로 n 구간으로 나눠 구간마다 무작위 1개 → 자료 전체에서 고르게 출제된다."""
    rng = rng or random.Random()
    usable = [c for c in chunks if len(c.text.strip()) >= MIN_PASSAGE_CHARS] or list(chunks)
    if n <= 0 or not usable:
        return []
    if n >= len(usable):
        return usable
    size = len(usable)
    buckets = [usable[i * size // n:(i + 1) * size // n] for i in range(n)]
    return [rng.choice(b) for b in buckets if b]


def filter_by_pages(chunks: Sequence[Hit], page_start: int, page_end: int) -> list[Hit]:
    """단원 범위(쪽)와 조금이라도 겹치는 청크만. 청크는 쪽 경계를 넘을 수 있어 앞뒤 단원 내용이 조금 섞일 수 있다."""
    return [c for c in chunks if c.page_start <= page_end and c.page_end >= page_start]


def trim_to_heading(chunks: Sequence[Hit], title: str) -> list[Hit]:
    """단원의 첫 쪽에는 앞 단원의 끝부분이 섞여 있다. 제목이 나오는 조각부터, 그 조각 안에서도 제목부터만 남긴다.
    제목을 못 찾으면 그대로 돌려준다. chunks 는 문서 순서여야 한다."""
    words = title.split()
    if not words:
        return list(chunks)
    pattern = re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"(?!\w)")
    for i, c in enumerate(chunks):
        m = pattern.search(c.text)
        if m:
            return [replace(c, text=c.text[m.start():]), *chunks[i + 1:]]
    return list(chunks)


def build_prompt(passage: Hit) -> str:
    return f"[자료] (출처: {passage.citation})\n{passage.text}"


def parse_question(data: dict, passage: Hit) -> Question:
    """모델이 준 JSON 을 검증해 Question 으로. 이상하면 ValueError."""
    q = str(data.get("question", "")).strip()
    raw = data.get("choices")
    answer = data.get("answer_index")
    if not q:
        raise ValueError("문제 문장이 비어 있어요")
    if not isinstance(raw, list) or len(raw) != CHOICES:
        raise ValueError(f"보기가 {CHOICES}개가 아니에요")
    choices = tuple(str(c).strip() for c in raw)
    if any(not c for c in choices) or len(set(choices)) != CHOICES:
        raise ValueError("보기가 비었거나 서로 같은 것이 있어요")
    if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < CHOICES:
        raise ValueError("정답 번호가 0~3 이 아니에요")
    notes = data.get("choice_notes")
    # 보기별 해설은 덤이라, 개수가 안 맞거나 비면 버리고 문제는 그대로 쓴다(문제 전체를 버리지 않는다)
    if isinstance(notes, list) and len(notes) == CHOICES and all(str(n).strip() for n in notes):
        choice_notes = tuple(strip_choice_numbers(str(n).strip()) for n in notes)
    else:
        choice_notes = ()
    return Question(
        question=q, choices=choices, answer_index=answer, explanation=strip_choice_numbers(str(data.get("explanation", "")).strip()),
        source=passage.source, page_start=passage.page_start, page_end=passage.page_end, passage=passage.text,
        choice_notes=choice_notes,
    )


_CHOICE_NO = re.compile(r"(?<![0-9가-힣])[1-4①-④]\s*번(?:\s*(?P<noun>보기|설명|선택지|항))?(?!째)")


def strip_choice_numbers(text: str) -> str:
    """해설 속 '3번 설명' 같은 보기 번호 표현을 '이 설명'으로 바꾼다.
    보기를 섞으면 화면의 번호가 모델이 쓴 번호와 달라지므로, 번호 대신 가리키는 말로 바꿔 둔다."""
    return _CHOICE_NO.sub(lambda m: "이 설명" if m.group("noun") == "설명" else "이 보기", text)


def shuffle_choices(q: Question, rng: random.Random | None = None) -> Question:
    """보기 순서를 섞고 정답 번호를 다시 계산한다(모델은 정답을 특정 번호에 몰아 두는 경향이 있어서)."""
    rng = rng or random.Random()
    order = list(range(CHOICES))
    rng.shuffle(order)
    return Question(
        question=q.question, choices=tuple(q.choices[i] for i in order), answer_index=order.index(q.answer_index),
        explanation=q.explanation, source=q.source, page_start=q.page_start, page_end=q.page_end, passage=q.passage,
        choice_notes=tuple(q.choice_notes[i] for i in order) if q.choice_notes else (),
    )


def _make_one(passage: Hit, llm: TutorLLM, system: str) -> tuple[Question | None, str, bool]:
    """청크 1개로 문제 1개. (문제 또는 None, 실패 메시지, API 자체의 문제인지).
    형식이 틀린 경우만 같은 청크로 한 번 더 시도한다."""
    last = ""
    for _ in range(1 + MAX_RETRY):
        try:
            data = llm.generate_json(build_prompt(passage), system=system, schema=SCHEMA)
            return parse_question(data, passage), "", False
        except (LLMFormatError, ValueError) as e:
            last = str(e)
        except LLMError as e:  # API 자체의 문제(키·한도·시간초과)는 계속해도 소용없다
            return None, str(e), True
    return None, last, False


def generate_quiz(
    passages: Sequence[Hit],
    llm: TutorLLM,
    rng: random.Random | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    *,
    system: str = SYSTEM_PROMPT,
    workers: int = 1,
) -> tuple[list[Question], list[str]]:
    """청크마다 1문제씩 만든다(청크 1개 = 문제 1개 = 근거 1곳). 못 만든 문제는 건너뛰고 (문제들, 오류 메시지들)을 돌려준다.

    workers > 1 이면 문제를 동시에 만든다(Gemini 호출이 문제 수만큼 순서대로 이어지면 오래 걸려서). 문제 순서는 청크 순서 그대로다.
    API 오류가 나면 아직 시작 안 한 호출은 취소하고 거기서 멈춘다. on_progress 는 항상 이 함수를 부른 스레드에서 호출된다.
    """
    rng = rng or random.Random()
    total = len(passages)
    outcomes: dict[int, tuple[Question | None, str, bool]] = {}
    if workers <= 1:
        for i, passage in enumerate(passages):
            outcomes[i] = _make_one(passage, llm, system)
            if on_progress:
                on_progress(len(outcomes), total)
            if outcomes[i][2]:
                break
    elif total:
        with ThreadPoolExecutor(max_workers=min(workers, total)) as pool:
            futures = {pool.submit(_make_one, p, llm, system): i for i, p in enumerate(passages)}
            for fut in as_completed(futures):
                i = futures[fut]
                if fut.cancelled():
                    continue
                outcomes[i] = fut.result()
                if on_progress:
                    on_progress(len(outcomes), total)
                if outcomes[i][2]:
                    for other in futures:
                        other.cancel()
    questions: list[Question] = []
    errors: list[str] = []
    for i in sorted(outcomes):  # 청크 순서대로 정리(보기 섞기도 이 순서로 해서 같은 시드면 결과가 같다)
        q, err, _api = outcomes[i]
        if q is not None:
            questions.append(shuffle_choices(q, rng))
        elif err:
            errors.append(err)
    return questions, list(dict.fromkeys(errors))


CIRCLED = "①②③④"


def followup_question(q: Question | dict, picked: int | None) -> str:
    """풀이 후 '선생님께 더 묻기'로 채팅에 보낼 질문. 문제·보기·내 답·정답을 담아 선생님이 바로 이어서 설명하게 한다."""
    d = q if isinstance(q, dict) else q.to_dict()
    lines = [f"퀴즈 문제를 더 설명해 주세요.", "", f"문제: {d['question']}"]
    lines += [f"{CIRCLED[k]} {c}" for k, c in enumerate(d["choices"])]
    right = d["answer_index"]
    if picked is None:
        lines += ["", f"저는 답을 고르지 않았고, 정답은 {CIRCLED[right]}번이에요."]
        lines.append("왜 정답이 이것인지, 다른 보기는 왜 틀렸는지 알려 주세요.")
    elif picked == right:
        lines += ["", f"저는 {CIRCLED[picked]}번을 골라 맞혔어요."]
        lines.append("왜 이 답이 맞는지, 다른 보기는 왜 틀렸는지 한 번 더 정리해 주세요.")
    else:
        lines += ["", f"저는 {CIRCLED[picked]}번을 골랐는데 정답은 {CIRCLED[right]}번이었어요."]
        lines.append(f"제가 고른 {CIRCLED[picked]}번이 왜 틀렸고 {CIRCLED[right]}번이 왜 맞는지 알려 주세요.")
    return "\n".join(lines)


def grade(questions: Sequence[Question | dict], selected: Sequence[int | None]) -> Result:
    """선택한 번호와 정답 번호를 비교해 채점한다. 고르지 않은 문제(None)는 오답."""
    def answer(q) -> int:
        return q["answer_index"] if isinstance(q, dict) else q.answer_index

    correct = tuple(sel is not None and sel == answer(q) for q, sel in zip(questions, selected))
    return Result(score=sum(correct), total=len(questions), correct=correct)


# ------------------------------------------------------------------ 저장 (선생님마다 마지막 퀴즈 1개)
# 다시 들어와도 내가 고른 답과 채점 결과를 볼 수 있게 JSON 파일로 둔다. 새 퀴즈를 만들면 덮어쓴다.
def _quiz_path(folder: Path, teacher_id: str) -> Path:
    return Path(folder) / f"{teacher_id}.json"


def save_quiz(folder: Path, teacher_id: str, state: dict) -> None:
    path = _quiz_path(folder, teacher_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # 쓰다 끊겨도 기존 파일이 깨지지 않게 통째로 교체


def load_quiz(folder: Path, teacher_id: str) -> dict | None:
    """저장된 퀴즈. 없거나 깨졌으면 None(앱이 죽지 않게)."""
    try:
        state = json.loads(_quiz_path(folder, teacher_id).read_text(encoding="utf-8"))
        if isinstance(state, dict) and state.get("questions") and "round" in state:
            state.setdefault("submitted", False)
            state.setdefault("selected", [])
            state.setdefault("draft", [])
            state.setdefault("skipped", 0)
            return state
    except (OSError, ValueError):
        pass
    return None


def delete_quiz(folder: Path, teacher_id: str) -> None:
    _quiz_path(folder, teacher_id).unlink(missing_ok=True)


# ------------------------------------------------------------------ 점수 기록 (선생님마다 최근 N회)
MAX_HISTORY = 30


def _history_path(folder: Path, teacher_id: str) -> Path:
    return Path(folder) / f"{teacher_id}.json"


def load_history(folder: Path, teacher_id: str) -> list[dict]:
    """점수 기록(오래된 것부터). 없거나 깨졌으면 빈 목록."""
    try:
        data = json.loads(_history_path(folder, teacher_id).read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict) and isinstance(e.get("score"), int) and isinstance(e.get("total"), int)]
    except (OSError, ValueError):
        pass
    return []


def add_history(folder: Path, teacher_id: str, result: Result, difficulty: str, scope: str, retry: bool = False) -> None:
    entries = load_history(folder, teacher_id)
    entries.append({
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "score": result.score, "total": result.total,
        "difficulty": difficulty if difficulty in DIFFICULTIES else DEFAULT_DIFFICULTY, "scope": scope, "retry": retry,
    })
    path = _history_path(folder, teacher_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries[-MAX_HISTORY:], ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def delete_history(folder: Path, teacher_id: str) -> None:
    _history_path(folder, teacher_id).unlink(missing_ok=True)


def wrong_only(state: dict) -> dict | None:
    """채점이 끝난 퀴즈 상태에서 틀린(못 푼 포함) 문제만 남긴 새 상태. 다 맞혔으면 None. 풀이 번호(round)는 올려 화면 상태를 새로 쓴다."""
    qs, sel = state["questions"], state.get("selected", [])
    if not state.get("submitted"):
        return None
    right = grade(qs, sel).correct
    left = [q for q, ok in zip(qs, right) if not ok]
    if not left:
        return None
    return {
        **{k: v for k, v in state.items() if k not in ("questions", "round", "submitted", "selected", "draft", "skipped")},
        "questions": left, "round": state.get("round", 0) + 1, "submitted": False, "selected": [], "draft": [],
        "skipped": 0, "retry": True,
    }
