"""답변 마크다운의 **굵게** 가 화면에 기호 그대로 보이는 문제를 고친다(표시할 때만 쓰고, 저장된 글은 그대로 둔다).

CommonMark 규칙상 '여는 ** 바로 앞이 글자이고 바로 뒤가 문장부호'이거나
'닫는 ** 바로 앞이 문장부호이고 바로 뒤가 글자'이면 굵게로 인식되지 않는다.
한국어는 `**주 키(Main Key)**입니다` 처럼 조사가 바로 붙어서 자주 걸린다.
→ 그 자리에만 눈에 안 띄는 얇은 공백(U+200A, 유니코드 '공백' 분류)을 끼워 넣는다.
코드 블록·인라인 코드 안은 건드리지 않는다.
"""
from __future__ import annotations

import re

HAIR = " "  # 머리카락 공백: 거의 안 보이지만 CommonMark 는 공백으로 취급한다

_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
_BOLD = re.compile(r"\*\*(?=\S)([^*\n]+?)\*\*")
_WORD = re.compile(r"[0-9A-Za-z가-힣]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _fix_plain(text: str) -> str:
    def repl(m: re.Match) -> str:
        inner = m.group(1)
        before = text[m.start() - 1] if m.start() > 0 else ""
        after = text[m.end()] if m.end() < len(text) else ""
        left, right = "**", "**"
        if before and _WORD.match(before) and _PUNCT.match(inner[0]):
            left = HAIR + "**"          # 글자 바로 뒤에서 문장부호로 시작하는 굵게
        if after and _WORD.match(after) and _PUNCT.match(inner[-1]):
            right = "**" + HAIR         # 문장부호로 끝나고 글자가 바로 이어지는 굵게
        return f"{left}{inner}{right}"

    return _BOLD.sub(repl, text)


def fix_markdown(text: str) -> str:
    if "**" not in text:
        return text
    parts = _CODE.split(text)  # 홀수 번째 조각이 코드
    return "".join(p if i % 2 else _fix_plain(p) for i, p in enumerate(parts))
