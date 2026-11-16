"""StudyBuddy 화면 (Streamlit).  실행: streamlit run app.py

선생님 = 이름 + 자료 묶음 (모델을 새로 만드는 게 아님).
  1) 선생님 만들기  →  2) '자료 관리'에서 자료(PDF) 넣기: 파싱·청킹 → 임베딩 → 저장  →  3) 대화
질문하면 그 선생님의 자료에서 관련 청크를 찾아 Gemini 가 그 자료를 근거로 답변한다.
선생님을 고르지 않으면 Gemini 일반 지식으로 답한다.
대화는 선생님마다 ChatGPT처럼 여러 세션으로 저장되고, 세션을 바꿨다 돌아와도 그 세션의 맥락(이력)이 이어진다.
"""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone

import streamlit as st
import streamlit.components.v1 as components

from studybuddy import export as exportlib
from studybuddy import lesson as lessonlib
from studybuddy import quiz as quizlib
from studybuddy import rag
from studybuddy import style as stylelib
from studybuddy.chunker import chunk_document
from studybuddy.config import load_settings
from studybuddy.embedder import Embedder
from studybuddy.llm import LLMError, TutorLLM, chat_system
from studybuddy.markdown_fix import fix_markdown
from studybuddy.materials import MaterialStore, needs_password, page_count, render_pages
from studybuddy.pdf_loader import (
    PasswordRequired,
    PDFParseError,
    ParsedDocument,
    WrongPassword,
    is_password_protected,
    parse_pdf,
)
from studybuddy.sessions import GENERAL, ChatStore, Session
from studybuddy.teachers import TeacherError, TeacherStore

st.set_page_config(page_title="StudyBuddy", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
    .stAppDeployButton, footer, #MainMenu {display: none !important;}
    .block-container {max-width: 820px; padding-top: 3.4rem; padding-bottom: 6rem;}
    h1, h2, h3, h4, h5 {font-weight: 700 !important; letter-spacing: -0.01em;}
    h1 {font-size: 1.75rem !important; padding: 0 0 0.1rem 0 !important;}
    h4 {margin-top: 0.4rem; font-size: 1.12rem !important;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 0.9rem;}
    [data-testid="stChatInput"] {border-radius: 1.1rem; box-shadow: 0 2px 12px rgba(31, 30, 29, 0.08);}

    /* 상단 바: 얇고 납작하게, 스크롤해도 맨 위에 붙어 있게(sticky). 카드·그림자 없이 아래 선만 */
    [data-testid="stHeader"] {height: 2.6rem; min-height: 0; background: #FAF9F5;}
    [data-testid="stLayoutWrapper"]:has(> .st-key-topbar), .st-key-topbar {
        position: sticky; top: 2.6rem; z-index: 100; background: #FAF9F5;}
    .st-key-topbar {border-bottom: 1px solid #E8E3D6; padding: 0.1rem 0 0.5rem;}
    .st-key-topbar [data-testid="stMarkdownContainer"] {line-height: 1.3;}
    .sb-crumb {display: flex; align-items: baseline; gap: 0.55rem; min-width: 0; white-space: nowrap; overflow: hidden;}
    .sb-crumb .sb-name {font-size: 1.3rem; font-weight: 700; letter-spacing: -0.01em; color: #1F1E1D;}
    .sb-crumb .sb-sep {color: #B9B3A2; font-weight: 400;}
    .sb-crumb .sb-here {font-size: 1.05rem; font-weight: 600; color: #3D3B37; overflow: hidden; text-overflow: ellipsis;}
    .sb-crumb .sb-meta {font-size: 0.85rem; color: #7A7568;}
    .sb-crumb .sb-name.is-link {font-size: 1.05rem; font-weight: 500; color: #7A7568;}

    /* 사이드바: 납작한 목록(선생님 행 · 대화 행), 선택된 행만 옅은 배경 */
    [data-testid="stSidebar"] button[data-testid^="stBaseButton"],
    [data-testid="stSidebar"] [data-testid="stPopover"] button {
        background: transparent; border: none; box-shadow: none; color: inherit;
        justify-content: flex-start; text-align: left;}
    [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stSidebar"] [data-testid="stPopover"] button:hover {background: #E6E2D8; color: inherit;}
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {background: #E2DDD0; color: #1F1E1D; font-weight: 600;}
    [data-testid="stSidebar"] .stButton button > div {width: 100%; justify-content: flex-start;}
    [data-testid="stSidebar"] .stButton button p {text-align: left; width: 100%; margin: 0;}
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {gap: 0.1rem; align-items: center;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {margin-top: 0.7rem; letter-spacing: 0.04em;}
    /* 펼침 토글(▸)과 ＋/🗑️ 는 작고 가운데 정렬, ＋/🗑️ 는 행에 마우스를 올릴 때 또렷하게 */
    [class*="st-key-tog_"] button, [class*="st-key-new_"] button, [class*="st-key-delsess_"] button {
        justify-content: center !important; padding-left: 0.1rem; padding-right: 0.1rem; min-width: 1.7rem;}
    [class*="st-key-tog_"] button > div, [class*="st-key-new_"] button > div, [class*="st-key-delsess_"] button > div {justify-content: center !important;}
    [class*="st-key-new_"], [class*="st-key-delsess_"] {opacity: 0.35; transition: opacity 0.15s;}
    [data-testid="stHorizontalBlock"]:hover [class*="st-key-new_"], [data-testid="stHorizontalBlock"]:hover [class*="st-key-delsess_"] {opacity: 1;}

    [class*="st-key-tog_"] p {font-size: 1.05rem;}

    /* 선생님 홈의 대화 목록: 카드 안에서는 테두리 없는 한 줄로 */
    [class*="st-key-home_sess_"] button, [class*="st-key-home_del_"] button {
        border: none; background: transparent; box-shadow: none; padding-left: 0.1rem;}
    [class*="st-key-home_sess_"] button {justify-content: flex-start; text-align: left; font-weight: 600; font-size: 1rem;}
    [class*="st-key-home_sess_"] button > div {width: 100%; justify-content: flex-start;}
    [class*="st-key-home_sess_"] button:hover, [class*="st-key-home_del_"] button:hover {background: #EFEBE3;}
    [class*="st-key-home_del_"] button {justify-content: center; min-width: 2.2rem;}
    [data-testid="stChatMessage"] {padding: 0.6rem 0.2rem;}
    [data-testid="stExpander"] {border-radius: 0.7rem;}

    /* 퀴즈 보기: 보기마다 한 줄 카드. 동그라미는 첫 줄(번호 ①②③④) 바로 옆에 붙이고, 글이 두 줄로 넘어가도 그대로 위에 둔다.
       고른 보기는 테두리·배경색으로 표시. 채점 뒤(비활성)에도 글자가 흐려지지 않게 한다. */
    [data-testid="stRadioGroup"] {gap: 0.45rem !important;}
    [data-testid="stRadioGroup"] > div {width: 100% !important;}
    [data-testid="stRadioOption"] {display: flex !important; box-sizing: border-box; width: 100%; margin: 0 !important;
        padding: 0.6rem 0.9rem !important; border: 1px solid #E3DFD3; border-radius: 0.75rem; background: #FFFFFF;
        transition: background .12s, border-color .12s;}
    [data-testid="stRadioOption"] > div {width: 100%; align-items: flex-start !important; gap: 0.6rem !important;}
    [data-testid="stRadioOption"] > div > div:first-child {flex: none; margin-top: 0.3rem;}
    [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {line-height: 1.55; font-size: 1rem;}
    [data-testid="stRadioOption"]:not([data-disabled="true"]) {cursor: pointer;}
    [data-testid="stRadioOption"]:not([data-disabled="true"]):hover {background: #F6F2EA;}
    [data-testid="stRadioOption"][data-selected="true"] {border-color: #C96442; background: #FBF1EC;}
    [data-testid="stRadioOption"][data-disabled="true"] {opacity: 1 !important;}
    [data-testid="stRadioOption"][data-disabled="true"] p {color: #5A564E !important; opacity: 1 !important;}
    [data-testid="stRadioOption"][data-disabled="true"][data-selected="true"] p {color: #1F1E1D !important;}

    /* 글꼴: 맑은 고딕으로 통일(맥에는 기본 설치가 없어서, 없으면 애플 고딕 → 노토 산스로 대체) */
    :root {
        --sb-font: "Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
        --sb-mono: "JetBrains Mono", "D2Coding", "SF Mono", Menlo, Consolas, "Malgun Gothic", "Apple SD Gothic Neo", monospace;
    }
    html, body, button, input, textarea, select,
    .stApp *:not([data-testid*="Icon"]):not(code):not(pre):not(code *):not(pre *),
    [data-baseweb="modal"] *:not([data-testid*="Icon"]):not(code):not(pre):not(code *):not(pre *),
    [data-baseweb="popover"] *:not([data-testid*="Icon"]) {font-family: var(--sb-font) !important;}
    [data-testid="stMarkdownContainer"] {line-height: 1.75;}
    [data-testid="stMarkdownContainer"] strong {color: #141413;}
    [data-testid="stMarkdownContainer"] a {color: #C96442; text-decoration-thickness: 1px; text-underline-offset: 2px;}
    [data-testid="stMarkdownContainer"] hr {margin: 1rem 0; border-color: #E4DFD2;}
    [data-testid="stMarkdownContainer"] blockquote {border-left: 3px solid #C96442; background: #F5F1E8;
        padding: 0.4rem 0.9rem; margin: 0.6rem 0; border-radius: 0 0.5rem 0.5rem 0; color: #3D3B37;}
    [data-testid="stMarkdownContainer"] table {border-collapse: separate; border-spacing: 0; border: 1px solid #E4DFD2;
        border-radius: 0.6rem; overflow: hidden; font-size: 0.92rem;}
    [data-testid="stMarkdownContainer"] th {background: #F0EEE6; font-weight: 700;}
    [data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td {padding: 0.45rem 0.8rem; border: none;
        border-bottom: 1px solid #E9E4D8;}
    [data-testid="stMarkdownContainer"] tr:last-child td {border-bottom: none;}

    /* 코드: 인라인은 작은 알약, 블록은 어두운 에디터 느낌(상단에 언어 이름 띠) */
    code, pre, [data-testid="stCode"] * {font-family: var(--sb-mono) !important;}
    [data-testid="stMarkdownContainer"] code:not([data-testid="stCode"] code) {
        background: #EFE9DB; color: #B5472A; border: 1px solid #E2DAC6; border-radius: 0.35rem;
        padding: 0.08rem 0.38rem; font-size: 0.86em; font-weight: 500;}
    [data-testid="stCode"] {background: #23221F; border: 1px solid #34322E; border-radius: 0.8rem; overflow: hidden;
        margin: 0.5rem 0 0.8rem; box-shadow: 0 2px 10px rgba(31, 30, 29, 0.14);}
    [data-testid="stCode"]::before {content: "CODE"; display: block; padding: 0.38rem 0.95rem; font-size: 0.7rem;
        letter-spacing: 0.1em; color: #A19D90; background: #2C2B27; border-bottom: 1px solid #3A3834;
        font-family: var(--sb-font);}
    [data-testid="stCode"]:has(code.language-sql)::before {content: "SQL";}
    [data-testid="stCode"]:has(code.language-python)::before {content: "PYTHON";}
    [data-testid="stCode"]:has(code.language-java)::before {content: "JAVA";}
    [data-testid="stCode"]:has(code.language-c)::before {content: "C";}
    [data-testid="stCode"]:has(code.language-bash)::before, [data-testid="stCode"]:has(code.language-shell)::before {content: "SHELL";}
    [data-testid="stCode"]:has(code.language-json)::before {content: "JSON";}
    [data-testid="stCode"]:has(code.language-javascript)::before {content: "JAVASCRIPT";}
    [data-testid="stCode"] pre {background: #23221F !important; padding: 0.7rem 1rem 0.85rem !important; margin: 0;}
    [data-testid="stCode"] pre > div {background: transparent !important;}
    [data-testid="stCode"] code {color: #E8E6DF !important; font-size: 0.88rem; line-height: 1.65;
        white-space: pre-wrap !important; word-break: break-word;}
    [data-testid="stCode"] button {color: #A19D90; background: transparent; top: 0.12rem;}
    [data-testid="stCode"] button:hover {color: #FFFFFF; background: #3A3834;}
    [data-testid="stCode"] .token.keyword, [data-testid="stCode"] .token.boolean {color: #F0906C !important; font-weight: 600;}
    [data-testid="stCode"] .token.string {color: #A9CB85 !important;}
    [data-testid="stCode"] .token.number {color: #E8BE74 !important;}
    [data-testid="stCode"] .token.function, [data-testid="stCode"] .token.builtin, [data-testid="stCode"] .token.class-name {color: #80B8DA !important;}
    [data-testid="stCode"] .token.operator, [data-testid="stCode"] .token.punctuation {color: #B9B5A8 !important;}
    [data-testid="stCode"] .token.comment {color: #8B887C !important; font-style: italic;}
    [data-testid="stCode"] .token.variable, [data-testid="stCode"] .token.property {color: #D5B3E8 !important;}

    /* ===== 전체 다듬기: 버튼 · 채팅 · 입력창 · 카드 · 사이드바 ===== */
    html, body {font-size: 15.5px;}
    .stApp {background: #FAF9F5;}
    ::-webkit-scrollbar {width: 8px; height: 8px;}
    ::-webkit-scrollbar-thumb {background: #D8D2C2; border-radius: 8px;}
    ::-webkit-scrollbar-thumb:hover {background: #C4BDAA;}
    [data-testid="stCaptionContainer"] {color: #756F63;}

    /* 본문 영역 버튼: 둥글고 부드럽게, 호버 때 포인트 색 */
    .stMain button[data-testid^="stBaseButton"] {
        border-radius: 0.75rem; border: 1px solid #DDD7C8; background: #FFFDF8; color: #2B2A27;
        transition: border-color .15s, background .15s, box-shadow .15s, transform .05s;}
    .stMain button[data-testid="stBaseButton-secondary"]:hover {
        border-color: #C96442; color: #B5502F; background: #FFF8F3; box-shadow: 0 2px 8px rgba(201, 100, 66, 0.12);}
    .stMain button[data-testid^="stBaseButton"]:active {transform: scale(0.98);}
    .stMain button[data-testid="stBaseButton-primary"] {
        background: #C96442; border-color: #C96442; color: #FFFFFF; font-weight: 700;}
    .stMain button[data-testid="stBaseButton-primary"]:hover {background: #B5502F; border-color: #B5502F; color: #FFFFFF;}

    /* 채팅: 질문은 말풍선, 답변은 배경 없이 읽기 편하게. 아바타는 동그랗게 */
    [data-testid="stChatMessage"] {gap: 0.8rem; padding: 0.5rem 0;}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #EFEADF; border-radius: 1.1rem; padding: 0.7rem 1rem; margin: 0.8rem 0 0.4rem;}
    [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
        width: 2rem; height: 2rem; border-radius: 50%; background: #FFFFFF; border: 1px solid #E4DFD2; font-size: 1.05rem;}
    [data-testid="stChatInput"] {border: 1px solid #DDD7C8; background: #FFFDF8; transition: border-color .15s, box-shadow .15s;}
    [data-testid="stChatInput"]:focus-within {border-color: #C96442; box-shadow: 0 2px 16px rgba(201, 100, 66, 0.18);}
    [data-testid="stChatInput"] textarea {font-size: 1rem;}
    [data-testid="stChatInput"] button {background: #C96442; color: #FFFFFF; border-radius: 0.7rem;}
    [data-testid="stChatInput"] button:hover {background: #B5502F;}
    [data-testid="stChatInput"] button:disabled {background: #E6E1D4; color: #A8A395;}

    /* 근거 카드(펼침) · 테두리 상자 */
    [data-testid="stExpander"] {border: 1px solid #E4DFD2; background: #FFFDF8; margin-top: 0.4rem;}
    [data-testid="stExpander"] summary {padding: 0.55rem 0.9rem; color: #5A564C; font-size: 0.92rem;}
    [data-testid="stExpander"] summary:hover {color: #B5502F;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color: #E4DFD2; transition: box-shadow .15s, border-color .15s;}
    .stMain [data-testid="stVerticalBlockBorderWrapper"] {background: #FFFDF8;}

    /* 맨 위 바: 긴 제목은 한 줄로 줄임표(...) */
    [data-testid="stLayoutWrapper"]:has(> .st-key-topbar) {background: #FAF9F5; padding-bottom: 0.4rem;}
    .st-key-topbar [data-testid="stColumn"], .st-key-topbar [data-testid="stMarkdownContainer"] {min-width: 0;}

    /* 작은 글 버튼(tertiary): 테두리 없이 글자만, 올리면 포인트 색 — 내보내기·삭제·보조 동작에 쓴다 */
    .stMain button[data-testid="stBaseButton-tertiary"] {
        border: none; background: transparent; box-shadow: none; color: #7A7568; font-size: 0.88rem;
        padding: 0.2rem 0.55rem; min-height: 2rem; border-radius: 0.6rem;}
    .stMain button[data-testid="stBaseButton-tertiary"]:hover {background: #EFEBE0; color: #B5502F; border: none; box-shadow: none;}
    .stMain button[data-testid="stBaseButton-tertiary"] p {font-size: 0.88rem !important;}

    /* 업로더: 영어 기본 문구를 한국어로 바꿔 보이게(원래 글자는 숨기고 ::after 로 대신 그린다) */
    [data-testid="stFileUploaderDropzone"] {padding: 1.1rem 1.2rem;}
    [data-testid="stFileUploaderDropzoneInstructions"] span {font-size: 0 !important; display: block;}
    [data-testid="stFileUploaderDropzoneInstructions"] span::after {
        content: "PDF를 끌어다 놓거나 파일을 선택하세요 · 파일당 최대 200MB"; font-size: 0.88rem; color: #5A564C;}
    [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] {display: none;}
    [data-testid="stFileUploaderDropzone"] button::after {content: "파일 선택"; font-size: 0.9rem; color: #2B2A27; margin-left: 0.3rem;}

    /* 점수 카드 · 채점 뒤 보기 카드(정답=초록, 내가 고른 오답=붉은 기운) */
    .sb-score {display: flex; align-items: center; gap: 1rem; padding: 0.95rem 1.2rem; border-radius: 1rem;
        border: 1px solid #E4DFD2; background: #FFFDF8; margin: 0.2rem 0 0.9rem;}
    .sb-score .num {font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1; color: #C96442;}
    .sb-score .num small {font-size: 1.05rem; font-weight: 600; color: #7A7568;}
    .sb-score .msg {font-size: 1rem; color: #3D3B37; font-weight: 600;}
    .sb-score .sub {font-size: 0.85rem; color: #7A7568; font-weight: 400;}
    .sb-score.good {background: #F1F8F2; border-color: #CFE6D3;} .sb-score.good .num {color: #2E7D4F;}
    .sb-score.mid {background: #FFF8EC; border-color: #F0DDB8;} .sb-score.mid .num {color: #B7791F;}
    .sb-score.low {background: #FDF3F0; border-color: #F1D2C8;} .sb-score.low .num {color: #C0462B;}
    .sb-opt {display: flex; gap: 0.6rem; align-items: flex-start; padding: 0.6rem 0.9rem; border: 1px solid #E3DFD3;
        border-radius: 0.75rem; background: #FFFFFF; margin-bottom: 0.45rem; line-height: 1.55; color: #5A564E;}
    .sb-opt .mark {flex: none; font-weight: 700; color: #8A857A;}
    .sb-opt .tag {margin-left: auto; flex: none; font-size: 0.74rem; font-weight: 700; padding: 0.05rem 0.5rem;
        border-radius: 999px; white-space: nowrap;}
    .sb-opt.ok {border-color: #7FBF93; background: #F1F8F2; color: #1F1E1D;}
    .sb-opt.ok .mark {color: #2E7D4F;} .sb-opt.ok .tag {background: #2E7D4F; color: #fff;}
    .sb-opt.bad {border-color: #E7A593; background: #FDF3F0; color: #1F1E1D;}
    .sb-opt.bad .mark {color: #C0462B;} .sb-opt.bad .tag {background: #C0462B; color: #fff;}
    .sb-qhead {display: flex; gap: 0.6rem; align-items: flex-start; justify-content: space-between; margin-bottom: 0.2rem;}
    .sb-badge {flex: none; font-size: 0.78rem; font-weight: 700; padding: 0.12rem 0.65rem; border-radius: 999px; white-space: nowrap;}
    .sb-badge.ok {background: #E3F2E7; color: #2E7D4F;} .sb-badge.bad {background: #FBE5DE; color: #C0462B;}
    .sb-explain {background: #F6F2E8; border-radius: 0.8rem; padding: 0.7rem 0.95rem; margin: 0.5rem 0 0.4rem; color: #3D3B37; line-height: 1.7; font-size: 0.95rem;}
    .sb-explain b {color: #8A5A2B;}

    /* 사이드바 로고 */
    .sb-logo {display: flex; align-items: center; gap: 0.55rem; font-size: 1.2rem; font-weight: 800; letter-spacing: -0.02em; color: #1F1E1D; padding: 0.2rem 0 0.4rem;}
    .sb-logo .mark {display: inline-flex; width: 1.7rem; height: 1.7rem; border-radius: 0.55rem; align-items: center; justify-content: center;
        background: #C96442; color: #fff; font-size: 0.95rem; font-weight: 800;}

    /* 선생님 홈: 학습 카드(퀴즈·레슨)와 목록 */
    .sb-card-title {font-size: 1.02rem; font-weight: 700; color: #1F1E1D; margin: 0;}
    .sb-card-sub {font-size: 0.86rem; color: #7A7568; margin: 0.15rem 0 0.7rem; line-height: 1.5;}
    .sb-welcome {padding: 3.2rem 0 1rem;}
    .sb-welcome .t {font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; color: #1F1E1D;}
    .sb-welcome .d {font-size: 0.98rem; color: #7A7568; margin-top: 0.45rem;}
    .sb-section {font-size: 0.82rem; font-weight: 700; letter-spacing: 0.04em; color: #7A7568; margin: 1.1rem 0 0.35rem;}
    .sb-empty {color: #8A857A; font-size: 0.92rem; padding: 0.4rem 0.1rem;}
    .sb-sess-date {font-size: 0.8rem; color: #8A857A; white-space: nowrap; text-align: right;}
    [data-testid="stMarkdownContainer"]:has(> .sb-sess-date), [data-testid="stMarkdownContainer"]:has(> .sb-file) {line-height: 1.2;}
    .sb-file {font-size: 0.95rem; font-weight: 600; color: #2B2A27; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
    .sb-file small {font-weight: 400; color: #8A857A; margin-left: 0.4rem;}

    /* 사이드바: 로고 크게, 목록 글씨는 한 단계 작고 차분하게 */
    [data-testid="stSidebar"] {border-right: 1px solid #E4DFD2;}
    [data-testid="stSidebar"] h3 {font-size: 1.25rem !important; margin-bottom: 0.2rem;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {text-transform: none; font-size: 0.78rem; color: #8A857A; font-weight: 700;}
    [data-testid="stSidebar"] .stButton button p {font-size: 0.93rem;}
    [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {color: #46433B;}
    [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {background: #E9E4D8; color: #1F1E1D; border: none; box-shadow: none;}
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {border-radius: 0.6rem;}

    /* 지표(전체 페이지·글자 수·조각 수)와 업로더 */
    [data-testid="stMetric"] {background: #FFFDF8; border: 1px solid #E4DFD2; border-radius: 0.8rem; padding: 0.7rem 0.9rem;}
    [data-testid="stMetricLabel"] {color: #8A857A;}
    [data-testid="stMetricValue"] {color: #C96442; font-weight: 700;}
    [data-testid="stFileUploaderDropzone"] {border: 1.5px dashed #CFC8B4; background: #FFFDF8; border-radius: 0.9rem;}
    [data-testid="stFileUploaderDropzone"]:hover {border-color: #C96442; background: #FFF8F3;}
    [data-testid="stAlert"] {border-radius: 0.8rem;}

    /* 위의 본문 버튼 규칙보다 우선: 카드 안의 대화 행·삭제 버튼은 테두리 없이 납작하게 */
    .stMain [class*="st-key-home_sess_"] button[data-testid^="stBaseButton"],
    .stMain [class*="st-key-home_del_"] button[data-testid^="stBaseButton"] {
        border: none; background: transparent; box-shadow: none; color: #2B2A27; border-radius: 0.6rem;}
    .stMain [class*="st-key-home_sess_"] button[data-testid^="stBaseButton"]:hover,
    .stMain [class*="st-key-home_del_"] button[data-testid^="stBaseButton"]:hover {
        background: #F1ECE0; color: #B5502F; box-shadow: none; border: none;}
    [data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {background: #FFFDF8 !important;}
    [data-testid="stChatInput"] {border-radius: 1.1rem;}

    /* 메시지 아래 작은 동작 버튼(👍 👎 ↻ ✏️), 중단 버튼, 대기 점 애니메이션 */
    .stMain [class*="st-key-fb_"] button[data-testid^="stBaseButton"],
    .stMain [class*="st-key-regen_"] button[data-testid^="stBaseButton"],
    .stMain [class*="st-key-editmsg_"] button[data-testid^="stBaseButton"] {
        border: none; background: transparent; box-shadow: none; color: #9A958A; font-size: 0.8rem;
        min-height: 1.9rem; padding: 0.1rem 0.5rem; border-radius: 0.5rem;}
    .stMain [class*="st-key-fb_"] button[data-testid^="stBaseButton"]:hover,
    .stMain [class*="st-key-regen_"] button[data-testid^="stBaseButton"]:hover,
    .stMain [class*="st-key-editmsg_"] button[data-testid^="stBaseButton"]:hover {
        background: rgba(31, 30, 29, 0.07); color: #1F1E1D; box-shadow: none; border: none;}
    .stMain [class*="st-key-fb_"] button[data-testid="stBaseButton-primary"] {
        background: #F7E7DE; color: #B5502F; font-weight: 400;}
    .stMain [class*="st-key-fb_"] button p {filter: grayscale(1); opacity: 0.55; transition: opacity .15s, filter .15s;}
    .stMain [class*="st-key-fb_"] button:hover p,
    .stMain [class*="st-key-fb_"] button[data-testid="stBaseButton-primary"] p {filter: none; opacity: 1;}
    .stMain [class*="st-key-fb_"] button p, .stMain [class*="st-key-regen_"] button p,
    .stMain [class*="st-key-editmsg_"] button p {font-size: 0.82rem !important;}
    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"] {gap: 0.2rem;}
    .stMain .st-key-stop_gen button[data-testid^="stBaseButton"] {
        border-radius: 999px; padding: 0.15rem 0.95rem; font-size: 0.85rem; color: #5A564C;}
    .sb-wait {display: flex; align-items: center; gap: 5px; color: #8A857A; padding: 0.35rem 0; font-size: 0.95rem;}
    .sb-wait span {width: 7px; height: 7px; border-radius: 50%; background: #C96442; opacity: 0.4;
        animation: sbBounce 1.2s infinite ease-in-out both;}
    .sb-wait span:nth-child(2) {animation-delay: 0.15s;}
    .sb-wait span:nth-child(3) {animation-delay: 0.3s; margin-right: 6px;}
    @keyframes sbBounce {0%, 80%, 100% {transform: scale(0.55); opacity: 0.35;} 40% {transform: scale(1); opacity: 1;}}
    .stMain [class*="st-key-home_sess_"] button p {font-size: 0.95rem !important; font-weight: 600; color: #2B2A27;}
    .stMain [class*="st-key-home_sess_"] button:hover p {color: #B5502F;}
    </style>
    """,
    unsafe_allow_html=True,
)
AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}
settings = load_settings()


def esc(text: object) -> str:
    """HTML 로 그릴 글자(선생님 이름·대화 제목 등 사용자가 쓴 글)를 안전하게 바꾼다. $ 는 수식으로 읽히지 않게 한다."""
    return html.escape(str(text), quote=True).replace("$", "&#36;")


@st.cache_data(show_spinner="PDF에서 텍스트를 추출하는 중...")
def parse_cached(data: bytes, name: str, password: str) -> ParsedDocument:
    return parse_pdf(data, name, password)


@st.cache_data(show_spinner=False)
def protected_cached(data: bytes) -> bool:
    return is_password_protected(data)


@st.cache_resource
def get_llm(api_key: str, model: str) -> TutorLLM:
    return TutorLLM(api_key=api_key, model=model)


@st.cache_resource
def get_store(chroma_dir: str, embedding_model: str) -> TeacherStore:
    """선생님 저장소는 한 번만 열어 재사용한다(임베딩 모델 로딩이 무거우므로)."""
    return TeacherStore(chroma_dir, Embedder(embedding_model))


def existing_store() -> TeacherStore | None:
    """저장 폴더가 이미 있을 때만 연다(아무것도 저장 안 한 첫 실행에서 폴더를 만들지 않도록)."""
    if not settings.chroma_dir.exists():
        return None
    return get_store(str(settings.chroma_dir), settings.embedding_model)


# ---------------------------------------------------------------- 상태
# 선생님(또는 일반)마다 여러 대화 세션이 디스크에 저장된다. 화면에는 지금 세션 하나(ss.messages)만 올라와 있다.
ss = st.session_state
ss.setdefault("messages", [])  # 지금 보고 있는 세션의 대화
ss.setdefault("session_id", None)  # None = 아직 저장 전인 새 대화
ss.setdefault("session_title", "")
ss.setdefault("teacher_id", None)
ss.setdefault("view", "chat")  # "chat" = 대화, "setup" = 자료 관리(자료 넣기)
ss.setdefault("expanded", [])  # 사이드바에서 펼쳐 둔 선생님(id 또는 "general")
ss.setdefault("quiz", None)  # 풀고 있는 퀴즈. 선생님마다 data/quizzes/ 에도 저장돼서 다시 들어와도 이어 볼 수 있음
ss.setdefault("name_nonce", 0)  # 새 선생님 이름 입력칸을 비우기 위한 번호
chat_store = ChatStore(settings.chats_dir)
materials = MaterialStore(settings.materials_dir)
MAX_HISTORY = 20  # Gemini 에 보내는 이전 대화 최대 개수(너무 길어지면 비용·지연이 커져서)


def chat_key() -> str:
    return ss.teacher_id or GENERAL


def open_session(session_id: str | None) -> None:
    """세션을 불러와 화면에 올린다. None 이면 빈 새 대화."""
    ss.pop("kb_saved", None)
    loaded = chat_store.load(chat_key(), session_id) if session_id else None
    ss.session_id = loaded.id if loaded else None
    ss.session_title = loaded.title if loaded else ""
    ss.messages = loaded.messages if loaded else []
    ss.view = "chat"
    ss.nav_nonce = ss.get("nav_nonce", 0) + 1  # 화면이 바뀌었다는 표시(아래 '이전 화면 숨기기'에서 씀)


def expand(key: str) -> None:
    if key not in ss.expanded:
        ss.expanded = [*ss.expanded, key]


def select_teacher(new_id: str | None, view: str | None = None) -> None:
    """선생님을 누르면 '선생님 홈'(프로젝트 화면)으로 간다. 자료가 아직 없으면 '자료 관리'부터.
    일반(자료 없이)은 빈 새 대화를 연다."""
    ss.teacher_id = new_id
    ss.pop("kb_saved", None)
    ss.nav_nonce = ss.get("nav_nonce", 0) + 1
    expand(new_id or GENERAL)
    if new_id is None:
        open_session(None)
    else:
        ss.session_id, ss.session_title, ss.messages = None, "", []
        has_docs = bool(store and store.open(new_id).count() > 0)
        ss.view = view or ("home" if has_docs else "setup")
    st.rerun()


def new_chat_in(teacher_id: str | None) -> None:
    """사이드바의 ＋: 그 선생님과 빈 새 대화를 연다(첫 질문을 보내야 대화 목록에 생긴다)."""
    ss.teacher_id = teacher_id
    expand(teacher_id or GENERAL)
    open_session(None)
    st.rerun()


def when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%m월 %d일 %H:%M")
    except (ValueError, TypeError):
        return ""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def msg_time(iso: str) -> str:
    """메시지 옆 작은 시간: 오늘이면 '오후 3:01', 아니면 '11월 9일 오후 3:01'."""
    try:
        t = datetime.fromisoformat(iso).astimezone()
    except (ValueError, TypeError):
        return ""
    hour12 = t.hour % 12 or 12
    clock = f"{'오전' if t.hour < 12 else '오후'} {hour12}:{t.minute:02d}"
    return clock if t.date() == datetime.now().astimezone().date() else f"{t.month}월 {t.day}일 {clock}"


_COPY_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/>'
    '<path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>'
)
_CHECK_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7"/></svg>'
)


def copy_row(m: dict) -> None:
    """작은 시간 + 복사 버튼(누르면 '복사됨'). 글 전체를 그대로 클립보드에 넣는다."""
    text = json.dumps(m["content"], ensure_ascii=False).replace("</", "<\\/")
    label = msg_time(m.get("ts", ""))
    components.html(
        f"""
        <style>
          html, body {{margin: 0; background: transparent;
            font-family: "Malgun Gothic","맑은 고딕","Apple SD Gothic Neo","Noto Sans KR",sans-serif;}}
          .row {{display: flex; align-items: center; gap: 10px; height: 28px; color: #9A958A; font-size: 12px;}}
          button {{display: inline-flex; align-items: center; gap: 5px; border: none; background: transparent;
            color: #9A958A; font: inherit; padding: 4px 8px; border-radius: 7px; cursor: pointer;
            transition: background .15s, color .15s;}}
          button:hover {{background: rgba(31,30,29,.07); color: #1F1E1D;}}
          button.done {{color: #3E8E5A;}}
        </style>
        <div class="row"><span>{label}</span>
          <button id="c" title="전체 복사">{_COPY_ICON}<span id="t">복사</span></button></div>
        <script>
          const text = {text};
          const btn = document.getElementById("c"), t = document.getElementById("t");
          function fallback() {{
            const a = document.createElement("textarea"); a.value = text; document.body.appendChild(a);
            a.select(); try {{ document.execCommand("copy"); }} catch (e) {{}} a.remove();
          }}
          btn.onclick = async () => {{
            try {{ await navigator.clipboard.writeText(text); }} catch (e) {{ fallback(); }}
            btn.classList.add("done"); btn.firstChild.outerHTML = `{_CHECK_ICON}`; t.textContent = "복사됨";
            setTimeout(() => {{ location.reload(); }}, 1400);
          }};
        </script>
        """,
        height=30,
    )


def save_current_session() -> bool:
    """질문-답변이 끝날 때마다 현재 세션을 저장한다(처음이면 세션을 만든다). 새로 만들었으면 True."""
    created_new = ss.session_id is None
    if created_new:
        session = chat_store.new_session(ss.messages[0]["content"])
        ss.session_id, ss.session_title = session.id, session.title
        created_at = session.created_at
    else:
        old = chat_store.load(chat_key(), ss.session_id)
        created_at = old.created_at if old else None
    chat_store.save(
        chat_key(),
        Session(
            id=ss.session_id, title=ss.session_title, created_at=created_at or "",
            updated_at="", messages=ss.messages,
        ),
    )
    return created_new


def finalize_interrupted() -> None:
    """답변 도중에 끊겼으면(■ 중단, 다른 버튼 클릭 등) 지금까지 받은 부분까지 대화에 남긴다."""
    inflight = ss.pop("inflight", None)
    if not inflight:
        return
    partial = inflight["partial"].strip()
    now = now_iso()
    reply = {
        "role": "assistant", "ts": now,
        "content": f"{partial}\n\n_(답변을 중단했어요)_" if partial else "_(답변을 중단했어요)_",
    }
    if partial and inflight.get("citations"):
        reply["citations"] = inflight["citations"]
    ss.messages += [{"role": "user", "content": inflight["q"], "ts": now}, reply]
    save_current_session()


finalize_interrupted()


def toggle_feedback(idx: int, value: str) -> None:
    m = ss.messages[idx]
    if m.get("fb") == value:
        m.pop("fb", None)
    else:
        m["fb"] = value
    save_current_session()
    st.rerun()


def regenerate_last() -> None:
    """마지막 질문-답변을 지우고 같은 질문을 다시 보낸다."""
    if len(ss.messages) >= 2 and ss.messages[-2]["role"] == "user" and ss.messages[-1]["role"] == "assistant":
        ss.pending_question = ss.messages[-2]["content"]
        ss.messages = ss.messages[:-2]
        st.rerun()


def message_footer(idx: int, m: dict) -> None:
    """메시지 아래 한 줄. 답변: 시간·복사 / 👍 👎 / 다시 생성(마지막 답만). 내 질문: 시간·복사 / 수정."""
    if m["role"] == "assistant":
        c_meta, c_up, c_down, c_re = st.columns([4, 0.7, 0.7, 1.9], vertical_alignment="center")
        with c_meta:
            copy_row(m)
        fb = m.get("fb")
        if c_up.button("👍", key=f"fb_up_{idx}", help="도움이 됐어요", type="primary" if fb == "up" else "secondary"):
            toggle_feedback(idx, "up")
        if c_down.button("👎", key=f"fb_down_{idx}", help="별로예요", type="primary" if fb == "down" else "secondary"):
            toggle_feedback(idx, "down")
        if idx == len(ss.messages) - 1 and c_re.button(
            "다시 생성", key=f"regen_{idx}", icon=":material/refresh:", help="같은 질문으로 답을 다시 만들어요"
        ):
            regenerate_last()
    else:
        c_meta, c_edit = st.columns([4, 1.6], vertical_alignment="center")
        with c_meta:
            copy_row(m)
        if c_edit.button("수정", key=f"editmsg_{idx}", icon=":material/edit:", help="질문을 고쳐서 이 지점부터 다시 물어요"):
            ss.edit_idx = idx
            st.rerun()


store = existing_store()
teachers = store.list() if store else []
active = next((t for t in teachers if t.id == ss.teacher_id), None)
if ss.teacher_id and active is None:  # 선택돼 있던 선생님이 사라진 경우
    ss.teacher_id = None
kb = store.open(active.id) if active else None
kb_sources = kb.list_sources() if kb else {}
view = ss.view if active else "chat"  # 선생님 없이는 '구성' 화면이 없다

# 화면(선생님·대화·퀴즈 등)이 바뀐 첫 실행에서는 이전 화면의 요소가 흐리게 남아 있다가 실행이 끝나야 사라진다.
# 답을 기다리는 동안 이전 내용이 보이지 않도록, 그 첫 실행에서만 남은(stale) 요소를 숨긴다.
_screen_key = (view, ss.teacher_id, ss.get("nav_nonce", 0))
if ss.get("_screen_key") != _screen_key:
    st.markdown(
        "<style>.stMain [data-stale='true'] {display: none !important;}"
        " .stMain [data-testid='stVerticalBlockBorderWrapper']:has([data-stale='true']):not(:has([data-stale='false']))"
        " {display: none !important;}"
        " .stMain [data-testid='stExpander']:has([data-stale='true']):not(:has([data-stale='false']))"
        " {display: none !important;}"
        " .stMain [data-testid='stHorizontalBlock']:has([data-stale='true']):not(:has([data-stale='false']))"
        " {display: none !important;}"
        " .stMain [data-testid='stLayoutWrapper']:has([data-stale='true']):not(:has([data-stale='false']))"
        " {display: none !important;}</style>",
        unsafe_allow_html=True,
    )
ss._screen_key = _screen_key

# ---------------------------------------------------------------- 사이드바: 선생님(프로젝트) 목록 + 대화 드롭다운
def sidebar_sessions(key: str, limit: int = 8) -> None:
    sessions = chat_store.list(key)
    if not sessions:
        st.caption("아직 대화가 없어요")
        return
    for sess in sessions[:limit]:
        _, c_title, c_del = st.columns([0.35, 5, 0.9], vertical_alignment="center")
        is_current = ss.view == "chat" and ss.session_id == sess.id and chat_key() == key
        if c_title.button(
            sess.title, key=f"sess_{sess.id}", use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            ss.teacher_id = None if key == GENERAL else key
            open_session(sess.id)
            st.rerun()
        if c_del.button("", key=f"delsess_{sess.id}", icon=":material/delete:", help="이 대화 삭제"):
            chat_store.delete(key, sess.id)
            if ss.session_id == sess.id and chat_key() == key:
                open_session(None)
            st.rerun()
    if len(sessions) > limit:
        st.caption(f"외 {len(sessions) - limit}개는 선생님 홈에서 볼 수 있어요")


def sidebar_row(key: str, label: str, teacher_id: str | None) -> None:
    """한 줄: [▸ 펼침] [이름 → 선생님 홈] [＋ 새 대화]. 펼치면 그 선생님의 대화 목록."""
    opened = key in ss.expanded
    c_tog, c_name, c_new = st.columns([0.7, 4.5, 0.8], vertical_alignment="center")
    if c_tog.button(
        "", key=f"tog_{key}", icon=":material/expand_more:" if opened else ":material/chevron_right:",
        help="대화 목록 펼치기/접기",
    ):
        ss.expanded = [k for k in ss.expanded if k != key] if opened else [*ss.expanded, key]
        st.rerun()
    here = ss.teacher_id == teacher_id and (
        ss.view != "chat" if teacher_id else (ss.view == "chat" and ss.session_id is None)
    )
    if c_name.button(label, key=f"pick_{key}", use_container_width=True, type="primary" if here else "secondary"):
        select_teacher(teacher_id)
    if c_new.button("", key=f"new_{key}", icon=":material/add:", help="새 대화"):
        new_chat_in(teacher_id)
    if opened:
        sidebar_sessions(key)


with st.sidebar:
    st.markdown('<div class="sb-logo"><span class="mark">S</span>StudyBuddy</div>', unsafe_allow_html=True)
    if ss.pop("_clear_search", False):
        ss.sidebar_search = ""
    search_text = st.text_input(
        "대화 검색", placeholder="대화 검색", key="sidebar_search", label_visibility="collapsed", icon=":material/search:"
    )
    if search_text.strip():
        names = {t.id: t.name for t in teachers}
        total = 0
        for key in [*(t.id for t in teachers), GENERAL]:
            where = "일반 대화" if key == GENERAL else names.get(key, "")
            for sess, snippet in chat_store.search(key, search_text):
                total += 1
                if st.button(sess.title, key=f"found_{sess.id}", use_container_width=True):
                    ss.teacher_id = None if key == GENERAL else key
                    if key not in ss.expanded:
                        ss.expanded = [*ss.expanded, key]
                    ss._clear_search = True
                    open_session(sess.id)
                    st.rerun()
                st.caption(f"{where}" + (f" · {snippet}" if snippet else ""))
        if not total:
            st.caption("검색 결과가 없어요")
    else:
        st.caption("선생님")
        for t in teachers:
            sidebar_row(t.id, t.name, t.id)
        with st.popover("새 선생님 만들기", icon=":material/add_circle:", use_container_width=True):
            new_name = st.text_input(
                "선생님 이름", placeholder="예: SQLD 선생님", key=f"new_teacher_name_{ss.name_nonce}",
                help="만든 다음 화면에서 PDF 자료를 올리면 그 자료로 공부하는 선생님이 돼요.",
            )
            if st.button("만들기", key="create_teacher", type="primary", use_container_width=True):
                try:
                    created = (store or get_store(str(settings.chroma_dir), settings.embedding_model)).create(new_name)
                except TeacherError as e:
                    st.error(str(e))
                else:
                    ss.name_nonce += 1
                    select_teacher(created.id, view="setup")

        st.caption("일반")
        sidebar_row(GENERAL, "일반 대화", None)

    st.divider()
    if settings.has_api_key:
        st.caption(f"● {settings.model} 연결됨")
    else:
        st.error(".env 에 GEMINI_API_KEY 가 없습니다.", icon="🔑")


# ---------------------------------------------------------------- 메인 머리: 선생님 이름 + 화면 전환
@st.cache_data(show_spinner="원문 페이지를 그리는 중...")
def render_cached(path: str, mtime_ns: int, page_start: int, page_end: int, password: str, text: str):
    return render_pages(path, page_start, page_end, password=password, highlight_text=text)


def ask_password(label: str, key: str, help: str | None = None) -> str:
    """비밀번호 입력칸 + '🔓 확인' 버튼. Enter 를 쳐도, 버튼을 눌러도 똑같이 입력값이 확정된다(form)."""
    with st.form(f"{key}_form", border=False):
        c_input, c_ok = st.columns([4, 1.2], vertical_alignment="bottom")
        password = c_input.text_input(label, type="password", key=key, help=help)
        c_ok.form_submit_button("확인", icon=":material/lock_open:", use_container_width=True)
    return password


@st.dialog("근거 원문", width="large")
def show_original(citation: dict) -> None:
    """근거가 된 PDF 쪽을 원본 그대로 열어 보여준다(근거 문장은 형광펜)."""
    path = materials.path(ss.teacher_id, citation["source"]) if ss.teacher_id else None
    if path is None:
        st.warning("원본 PDF가 저장돼 있지 않아요. '자료 관리'에서 이 자료를 다시 저장하면 볼 수 있어요.")
        return
    st.caption(f"{citation['citation']} · 노란 형광펜이 근거로 쓰인 문장이에요")
    password = materials.get_password(ss.teacher_id, citation["source"])  # 저장해 둔 비밀번호가 있으면 묻지 않는다
    if needs_password(path) and not password:
        password = ask_password("PDF 비밀번호 (한 번 입력하면 기억해요)", "original_pw")
        if not password:
            st.info("암호가 걸린 PDF예요. 비밀번호를 입력하고 확인을 누르세요.")
            return
    try:
        pages = render_cached(
            str(path), path.stat().st_mtime_ns, citation["page_start"], citation["page_end"],
            password, citation["text"],
        )
    except (PasswordRequired, WrongPassword) as e:
        materials.forget_password(ss.teacher_id, citation["source"])  # 틀린(바뀐) 비밀번호는 지우고 다시 받는다
        st.error(str(e))
        return
    if password:
        materials.save_password(ss.teacher_id, citation["source"], password)
    for number, png, marked in pages:
        st.image(png, caption=f"p.{number}" + ("" if marked else " (근거 문장 위치를 찾지 못했어요)"))
    if citation["page_end"] - citation["page_start"] + 1 > len(pages):
        st.caption(f"앞의 {len(pages)}쪽만 보여줬어요.")


@st.cache_data(show_spinner=False)
def page_count_cached(path: str, mtime_ns: int, password: str) -> int:
    return page_count(path, password)


@st.dialog("자료 열람", width="large")
def view_material(name: str) -> None:
    """저장해 둔 원본 PDF를 쪽 단위로 넘겨 보며 열람한다(자료 관리에서 연다)."""
    path = materials.path(ss.teacher_id, name) if ss.teacher_id else None
    if path is None:
        st.warning("원본 PDF가 저장돼 있지 않아요. 이 자료를 지우고 다시 저장하면 열람할 수 있어요.")
        return
    st.caption(name)
    password = materials.get_password(ss.teacher_id, name)
    if needs_password(path) and not password:
        password = ask_password("PDF 비밀번호 (한 번 입력하면 기억해요)", "viewer_pw")
        if not password:
            st.info("암호가 걸린 PDF예요. 비밀번호를 입력하고 확인을 누르세요.")
            return
    mtime = path.stat().st_mtime_ns
    try:
        total = page_count_cached(str(path), mtime, password)
    except (PasswordRequired, WrongPassword) as e:
        materials.forget_password(ss.teacher_id, name)
        st.error(str(e))
        return
    if password:
        materials.save_password(ss.teacher_id, name, password)

    page_key = f"viewer_page_{name}"
    ss[page_key] = min(max(int(ss.get(page_key, 1)), 1), total)

    def go(delta: int) -> None:
        ss[page_key] = min(max(ss[page_key] + delta, 1), total)

    c_prev, c_page, c_next = st.columns([1, 1.4, 1], vertical_alignment="center")
    c_prev.button("이전", key="viewer_prev", icon=":material/chevron_left:", on_click=go, args=(-1,), disabled=ss[page_key] <= 1, use_container_width=True)
    c_page.number_input("쪽", 1, total, key=page_key, label_visibility="collapsed", help=f"전체 {total}쪽")
    c_next.button("다음", key="viewer_next", icon=":material/chevron_right:", icon_position="right", on_click=go, args=(1,), disabled=ss[page_key] >= total, use_container_width=True)
    st.caption(f"{ss[page_key]} / {total}쪽")
    number, png, _ = render_cached(str(path), mtime, ss[page_key], ss[page_key], password, "")[0]
    st.image(png, caption=f"p.{number}")


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#$|~])")


def preview_text(text: str, limit: int = 160) -> str:
    """근거 본문을 화면용 짧은 미리보기로 다듬는다(쪽 번호 줄 제거, 줄바꿈·공백 정리, 마크다운 기호 무력화)."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not re.fullmatch(r"-\s*\d+\s*-", ln)]
    flat = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if len(flat) > limit:
        flat = flat[:limit].rstrip() + "…"
    return _MD_SPECIAL.sub(r"\\\1", flat)  # *, _, $ 등이 굵게·기울임·수식으로 바뀌지 않게


def short_name(name: str, limit: int = 30) -> str:
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    return stem if len(stem) <= limit else stem[: limit - 1] + "…"


def show_citations(citations: list[dict], key_prefix: str) -> None:
    sources = {c["source"] for c in citations if c.get("source")}
    one_source = len(sources) == 1
    label = f"근거 {len(citations)}곳" + (f" · {short_name(next(iter(sources)), 26)}" if one_source else "")
    with st.expander(label, icon=":material/format_quote:"):
        for i, c in enumerate(citations):
            has_page = bool(c.get("source") and c.get("page_start"))
            pages = f"p.{c['page_start']}" if c.get("page_start") == c.get("page_end") else f"p.{c['page_start']}–{c['page_end']}"
            with st.container(border=True):
                head, btn = st.columns([4, 1.3], vertical_alignment="center")
                if not has_page:
                    head.markdown(f"**{i + 1}.** {c['citation']}")
                elif one_source:
                    head.markdown(f"**{i + 1}.** **{pages}**")
                else:
                    head.markdown(f"**{i + 1}.** **{pages}** · :gray[{short_name(c['source'], 24)}]")
                st.caption(preview_text(c["text"]))
                if (
                    ss.teacher_id and has_page and materials.path(ss.teacher_id, c["source"])
                    and btn.button(
                        "원문", key=f"open_{key_prefix}_{i}", icon=":material/description:", use_container_width=True,
                        help=f"근거가 나온 쪽을 원본 PDF 그대로 열어요 (유사도 {1 - c['distance']:.2f})",
                    )
                ):
                    show_original(c)


_WAIT_HTML = '<div class="sb-wait"><span></span><span></span><span></span>답변을 준비하고 있어요</div>'


def ingest_pdf(f) -> str:
    """채팅창에 끌어다 놓은 PDF 를 이 선생님의 자료로 저장한다. 화면에 띄울 결과 문장을 돌려준다."""
    name, data = f.name, f.getvalue()
    try:
        doc = parse_cached(data, name, materials.get_password(active.id, name) or "")
    except (PasswordRequired, WrongPassword):
        return f"'{short_name(name, 24)}' 은(는) 여기서 바로 열 수 없어요. '자료 관리'에서 올려 주세요."
    except PDFParseError as e:
        return f"'{short_name(name, 24)}': {e}"
    if doc.is_empty:
        return f"'{short_name(name, 24)}': 텍스트를 추출하지 못했어요(스캔본·이미지 PDF는 지원하지 않아요)."
    chunks = chunk_document(doc, settings.chunk_max_chars, settings.chunk_overlap)
    with st.spinner(f"'{short_name(name, 24)}' 저장하는 중..."):
        materials.save(active.id, doc.name, data)
        kb.add_document(chunks)
    return f"'{short_name(doc.name, 24)}' 저장 완료 · {len(chunks)}조각"


SUB_TITLES = {"setup": "자료 관리", "quiz": "퀴즈", "lesson": "레슨"}


def crumb(*, name: str, here: str | None = None, meta: str | None = None, link: bool = False) -> str:
    """상단 바 왼쪽 글. 선생님 이름 + (화면 이름 | 작은 설명) 한 줄."""
    out = f'<div class="sb-crumb"><span class="sb-name{" is-link" if link else ""}">{esc(name)}</span>'
    if here:
        out += f'<span class="sb-sep">/</span><span class="sb-here">{esc(here)}</span>'
    if meta:
        out += f'<span class="sb-meta">{esc(meta)}</span>'
    return out + "</div>"


with st.container(key="topbar"):  # 스크롤해도 항상 위에 붙어 있는 얇은 바(CSS: .st-key-topbar)
    if active and view in ("home", "setup", "quiz", "lesson"):
        top_title, top_action = st.columns([5, 1.7], vertical_alignment="center")
        if view == "home":
            meta = f"자료 {len(kb_sources)}개 · {sum(kb_sources.values())}조각" if kb_sources else "자료 없음"
            top_title.markdown(crumb(name=active.name, meta=meta), unsafe_allow_html=True)
            if top_action.button("자료 관리", key="view_setup", icon=":material/folder_open:", use_container_width=True):
                ss.view = "setup"
                st.rerun()
        else:
            top_title.markdown(crumb(name=active.name, here=SUB_TITLES[view], link=True), unsafe_allow_html=True)
            if top_action.button("선생님 홈", key="view_home", icon=":material/arrow_back:", use_container_width=True):
                ss.pop("kb_saved", None)
                ss.view = "home"
                st.rerun()
    else:  # 대화 화면: 'Claude 프로젝트 안의 대화'처럼  선생님 / 대화 제목
        crumb_title = ss.session_title or "새 대화"

        def rename_popover() -> None:
            with st.popover("", icon=":material/edit:", help="대화 이름 바꾸기"):
                new_title = st.text_input("대화 이름", value=ss.session_title, key=f"rename_{ss.session_id}")
                if st.button("저장", key="rename_save", type="primary", use_container_width=True):
                    if chat_store.rename(chat_key(), ss.session_id, new_title):
                        ss.session_title = chat_store.load(chat_key(), ss.session_id).title
                    st.rerun()

        if active:
            crumb_col, c_rename, top_action = st.columns([5, 0.7, 1.7], vertical_alignment="center")
            crumb_col.markdown(crumb(name=active.name, here=crumb_title, link=True), unsafe_allow_html=True)
            if ss.session_id:
                with c_rename:
                    rename_popover()
            if top_action.button("선생님 홈", key="view_home", icon=":material/home:", use_container_width=True):
                ss.view = "home"
                st.rerun()
        else:
            crumb_col, c_rename = st.columns([6, 0.7], vertical_alignment="center")
            crumb_col.markdown(crumb(name="일반 대화", here=crumb_title, link=True), unsafe_allow_html=True)
            if ss.session_id:
                with c_rename:
                    rename_popover()

# ---------------------------------------------------------------- 메인: 선생님 홈 (프로젝트 화면)
if view == "home":
    if not kb_sources:
        st.info("아직 공부한 자료가 없어요. PDF를 올리면 이 선생님이 그 내용으로 답해요.")
        if st.button("자료 올리기", key="goto_setup", icon=":material/upload_file:", type="primary"):
            ss.view = "setup"
            st.rerun()
    with st.container():  # 컨테이너 안에 두면 화면 맨 아래가 아니라 이 자리(카드 아래)에 놓인다
        first_question = st.chat_input(f"{active.name}에게 물어보세요", key="home_input")
    if first_question:
        ss.pending_question = first_question
        open_session(None)  # 새 세션으로 대화 화면을 열고, 그 화면이 이 질문을 이어서 처리한다
        st.rerun()

    last_quiz = quizlib.load_quiz(settings.quizzes_dir, active.id)
    if last_quiz and last_quiz["submitted"]:
        r = quizlib.grade(last_quiz["questions"], last_quiz["selected"])
        hint = f"지난 퀴즈 {r.total}문제 중 {r.score}문제 맞힘"
    elif last_quiz:
        hint = "풀던 퀴즈가 있어요"
    else:
        hint = "자료에서 문제를 만들어 풀고 채점해요"
    last_lesson = lessonlib.load_lesson(settings.lessons_dir, active.id)
    if last_lesson:
        lhint = f"{'끝낸' if last_lesson['done'] else '하던'} 레슨 · {short_name(last_lesson['title'], 24)}"
    else:
        lhint = "단원을 골라 한 개념씩 배워요"

    col_quiz, col_lesson = st.columns(2, gap="medium")
    with col_quiz, st.container(border=True):
        st.markdown(f'<p class="sb-card-title">퀴즈</p><p class="sb-card-sub">{esc(hint)}</p>', unsafe_allow_html=True)
        if st.button(
            "이어서 풀기" if last_quiz and not last_quiz["submitted"] else ("결과 보기" if last_quiz else "퀴즈 풀기"),
            key="open_quiz", icon=":material/quiz:", use_container_width=True, disabled=not kb_sources,
        ):
            ss.view = "quiz"
            st.rerun()
    with col_lesson, st.container(border=True):
        st.markdown(f'<p class="sb-card-title">레슨</p><p class="sb-card-sub">{esc(lhint)}</p>', unsafe_allow_html=True)
        if st.button(
            "이어서 하기" if last_lesson and not last_lesson["done"] else ("다시 보기" if last_lesson else "레슨 시작"),
            key="open_lesson", icon=":material/school:", use_container_width=True, disabled=not kb_sources,
        ):
            ss.view = "lesson"
            st.rerun()

    st.markdown('<div class="sb-section">최근 대화</div>', unsafe_allow_html=True)
    home_sessions = chat_store.list(active.id)[:30]
    if not home_sessions:
        st.markdown('<div class="sb-empty">아직 대화가 없어요. 위 입력창에 질문을 쓰면 시작돼요.</div>', unsafe_allow_html=True)
    else:
        with st.container(border=True):
            for sess in home_sessions:
                c_row, c_date, c_del = st.columns([7, 2.2, 0.8], vertical_alignment="center")
                if c_row.button(sess.title, key=f"home_sess_{sess.id}", use_container_width=True):
                    open_session(sess.id)
                    st.rerun()
                c_date.markdown(f'<div class="sb-sess-date">{esc(when(sess.updated_at))}</div>', unsafe_allow_html=True)
                if c_del.button("", key=f"home_del_{sess.id}", icon=":material/delete:", help="이 대화 삭제"):
                    chat_store.delete(active.id, sess.id)
                    st.rerun()

    st.markdown('<div class="sb-section">공부한 자료</div>', unsafe_allow_html=True)
    with st.container(border=True):
        if kb_sources:
            for name, n in kb_sources.items():
                c_file, c_open = st.columns([6, 1.6], vertical_alignment="center")
                c_file.markdown(
                    f'<div class="sb-file">{esc(short_name(name, 44))}<small>{n}조각</small></div>', unsafe_allow_html=True
                )
                if c_open.button("열기", key=f"view_{name}", icon=":material/menu_book:", help="원본 PDF 열람", use_container_width=True):
                    ss[f"viewer_page_{name}"] = 1
                    view_material(name)
        else:
            st.markdown('<div class="sb-empty">자료가 없어요</div>', unsafe_allow_html=True)

    # 설명 스타일: 이 선생님이 답변·레슨·퀴즈 해설을 어떤 말투·방식으로 할지(프롬프트 방식, 바꾸면 바로 저장)
    saved_style = stylelib.load_style(settings.teacher_settings_dir, active.id)

    def keep_style_open() -> None:  # 바꾼 직후 다시 그릴 때 카드가 접히지 않게
        ss.style_open_for = active.id

    st.markdown('<div class="sb-section">설정</div>', unsafe_allow_html=True)
    with st.expander("설명 스타일", icon=":material/tune:", expanded=ss.get("style_open_for") == active.id):
        style_keys = list(stylelib.STYLES)
        picked_style = st.selectbox(
            "스타일", style_keys, index=style_keys.index(saved_style["style"]),
            format_func=lambda k: stylelib.STYLES[k][0], key=f"style_pick_{active.id}", on_change=keep_style_open,
            help="말투와 설명 방식만 바뀌어요. 자료에 있는 내용만 쓰고 출처를 밝히는 규칙은 그대로예요. 다음 질문부터 적용돼요.",
        )
        picked_custom = st.text_input(
            "추가 요청 (선택)", value=saved_style["custom"], max_chars=stylelib.MAX_CUSTOM_LEN, key=f"style_custom_{active.id}",
            placeholder="예: 예시를 꼭 하나씩 들어 줘 / 영어 용어는 함께 적어 줘", on_change=keep_style_open,
        )
        new_style = stylelib.normalize({"style": picked_style, "custom": picked_custom})
        if new_style != saved_style:
            stylelib.save_style(settings.teacher_settings_dir, active.id, new_style)
            st.caption("저장했어요")

# ---------------------------------------------------------------- 메인: 대화
elif view == "chat":
    for note in ss.pop("toasts", []):
        st.toast(note)
    # 입력창은 화면 맨 아래에 붙으니 먼저 불러도 자리가 같다. 먼저 읽어 두는 이유: 방금 보낸 질문이 있으면
    # 안내 문구(빈 대화 화면)를 그리지 않기 위해서 — 그려 두면 답이 오는 동안 질문 위에 남아 있다.
    raw_input = st.chat_input(
        f"{active.name}에게 물어보세요" if active else "무엇이든 물어보세요", key="chat_input",
        accept_file="multiple" if active else False, file_type=["pdf"],
    )
    if not ss.messages and not ss.get("pending_question") and not raw_input:
        if active and not kb_sources:
            st.markdown("#### 아직 공부한 자료가 없어요")
            st.caption("PDF를 올리면 이 선생님이 그 내용으로 답해요.")
            if st.button("자료 올리기", key="goto_setup", icon=":material/upload_file:", type="primary"):
                ss.view = "setup"
                st.rerun()
        elif active:
            st.markdown(
                '<div class="sb-welcome"><div class="t">무엇이 궁금하세요?</div>'
                '<div class="d">올린 자료를 근거로 답하고, 근거가 된 쪽수를 함께 보여줘요.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sb-welcome"><div class="t">무엇이든 물어보세요</div>'
                '<div class="d">내 자료로 공부하려면 왼쪽에서 새 선생님을 만들고 PDF를 올려 보세요.</div></div>',
                unsafe_allow_html=True,
            )
    for idx, m in enumerate(ss.messages):
        with st.chat_message(m["role"], avatar=AVATARS.get(m["role"])):
            if m["role"] == "user" and ss.get("edit_idx") == idx:  # 질문 수정 중: 보내면 이 지점부터 다시 시작
                new_text = st.text_area(
                    "질문 수정", value=m["content"], key=f"edit_text_{idx}", label_visibility="collapsed"
                )
                c_send, c_cancel, _ = st.columns([1, 1, 4])
                if c_send.button("보내기", key=f"edit_send_{idx}", type="primary") and new_text.strip():
                    ss.edit_idx = None
                    ss.messages = ss.messages[:idx]
                    ss.pending_question = new_text.strip()
                    st.rerun()
                if c_cancel.button("취소", key=f"edit_cancel_{idx}"):
                    ss.edit_idx = None
                    st.rerun()
                continue
            st.markdown(fix_markdown(m["content"]) if m["role"] == "assistant" else m["content"])
            if m.get("citations"):
                show_citations(m["citations"], f"m{idx}")
            message_footer(idx, m)

    question, attached = None, []
    if isinstance(raw_input, str):
        question = raw_input
    elif raw_input:
        question = (raw_input.get("text") or "").strip() or None
        attached = list(raw_input.get("files") or [])
    if attached and active is not None and kb is not None:  # 끌어다 놓은 PDF → 이 선생님 자료로 저장
        ss.setdefault("toasts", []).extend(ingest_pdf(f) for f in attached)
        kb_sources = kb.list_sources()
        if not question:
            st.rerun()
    if not question:
        question = ss.pop("pending_question", None)  # 선생님 홈에서 입력한 첫 질문 · 다시 생성 · 질문 수정
    if question:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(question)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            hits = []
            if kb is not None and kb_sources:
                with st.spinner("자료에서 관련 내용을 찾는 중..."):
                    hits = rag.retrieve(
                        kb, rag.build_search_query(question, ss.messages), settings.top_k, settings.max_distance,
                        settings.hybrid_search,
                    )
            if kb is not None and not hits:
                answer = (
                    "업로드한 자료에서 관련 내용을 찾지 못했어요."
                    if kb_sources
                    else "이 선생님에게는 아직 저장된 자료가 없어요. '자료 관리'에서 PDF를 넣어 주세요."
                )
                st.markdown(answer)
                ss.messages += [
                    {"role": "user", "content": question, "ts": now_iso()},
                    {"role": "assistant", "content": answer, "ts": now_iso()},
                ]
                if save_current_session():
                    st.rerun()  # 사이드바 대화 목록에 새 대화가 보이도록
            else:
                try:
                    llm = get_llm(settings.api_key, settings.model)
                    style_cfg = stylelib.load_style(settings.teacher_settings_dir, active.id) if active else None
                    # 고른 설명 스타일이 있을 때만 시스템 프롬프트를 바꿔 보낸다(기본이면 예전과 똑같이 호출)
                    sys_kw = {"system": chat_system(bool(hits), style_cfg)} if stylelib.style_block(style_cfg) else {}
                    citations = rag.to_citations(hits)
                    ss.inflight = {"q": question, "partial": "", "citations": citations}  # 끊겨도 받은 만큼은 남긴다
                    text_area = st.container()
                    stop_slot = st.empty()
                    stop_slot.button("■ 중단", key="stop_gen", help="지금까지 받은 답까지만 남기고 멈춰요")
                    with text_area:
                        waiting = st.empty()
                        waiting.markdown(_WAIT_HTML, unsafe_allow_html=True)

                        def tracked():
                            first = True
                            for piece in llm.stream_answer(
                                question, ss.messages[-MAX_HISTORY:], context=rag.to_context(hits) or None, **sys_kw
                            ):
                                if first:
                                    waiting.empty()
                                    first = False
                                ss.inflight["partial"] += piece
                                yield piece

                        answer = st.write_stream(tracked())
                except LLMError as e:
                    ss.pop("inflight", None)
                    st.error(str(e))
                else:
                    ss.pop("inflight", None)
                    if rag.is_not_found(answer):  # '자료에서 찾지 못했어요'면 같이 찾아 둔 조각은 답과 무관하니 근거로 붙이지 않는다
                        citations = []
                    now = now_iso()
                    ss.messages += [
                        {"role": "user", "content": question, "ts": now},
                        {"role": "assistant", "content": answer, "ts": now,
                         **({"citations": citations} if citations else {})},
                    ]
                    if save_current_session() and settings.has_api_key:  # 새 대화면 짧은 제목을 붙인다
                        try:
                            ss.session_title = llm.suggest_title(question, answer)
                            save_current_session()
                        except LLMError:
                            pass
                    st.rerun()  # 저장된 기록 그대로 다시 그림(근거 + 원문 열기 버튼 포함, 사이드바 대화 목록 갱신)
    if ss.messages and not question:
        chat_title = ss.session_title or ss.messages[0]["content"][:30]
        st.download_button(
            "대화 내보내기", exportlib.chat_markdown(active.name if active else None, chat_title, ss.messages),
            file_name=f"{exportlib.safe_filename(chat_title, '대화')}.md", mime="text/markdown", key="export_chat",
            icon=":material/download:", type="tertiary", help="질문·답변과 근거(파일·쪽)를 마크다운(.md) 파일로 저장해요",
        )

# ---------------------------------------------------------------- 메인: 퀴즈 (설계: docs/08)
elif view == "quiz":
    CIRCLED = "①②③④"

    def inline_md(text: str) -> str:
        """HTML 로 그리는 글에서도 `코드`와 **굵게**만은 살린다(그 밖의 글자는 모두 이스케이프)."""
        out = esc(text)
        out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", out)

    def show_quiz_history() -> None:
        """풀어 본 기록(최근 순). 점수는 그때그때 제출할 때 쌓인다."""
        entries = quizlib.load_history(settings.quiz_history_dir, active.id)
        if not entries:
            return
        with st.expander(f"점수 기록 · 최근 {min(len(entries), 10)}회", icon=":material/history:"):
            for e in reversed(entries[-10:]):
                diff = quizlib.DIFFICULTIES.get(e.get("difficulty"), quizlib.DIFFICULTIES[quizlib.DEFAULT_DIFFICULTY])[0]
                tail = " · 틀린 문제 다시 풀기" if e.get("retry") else ""
                st.markdown(
                    f"**{e['score']}/{e['total']}**  :gray[{when(e.get('at', ''))} · {diff} · {short_name(str(e.get('scope', '')), 30)}{tail}]"
                )
            best = max(e["score"] / e["total"] for e in entries if e["total"])
            st.caption(f"전체 {len(entries)}회 · 가장 높은 정답률 {round(best * 100)}%")
    quiz = ss.get("quiz")
    if not quiz or quiz["teacher"] != active.id:  # 다른 선생님으로 바뀌었거나 새로 들어옴 → 저장된 퀴즈를 불러온다
        quiz = ss.quiz = quizlib.load_quiz(settings.quizzes_dir, active.id)
        if quiz:
            quiz["teacher"] = active.id
    if not kb_sources:
        st.info("공부한 자료가 있어야 퀴즈를 낼 수 있어요.")
        if st.button("자료 올리기", key="goto_setup", icon=":material/upload_file:", type="primary"):
            ss.view = "setup"
            st.rerun()
    elif quiz is None:  # 1) 퀴즈 만들기
        st.markdown("#### 새 퀴즈")
        st.caption("올린 자료에서 4지선다 문제를 만들어요.")
        c_n, c_d = st.columns(2)
        n_questions = c_n.number_input(
            "문항 수", 3, 10, 5, key="quiz_n", help="문항마다 Gemini를 한 번씩 불러요. 많을수록 오래 걸리고 비용이 조금 늘어요.",
        )
        difficulty = c_d.selectbox(
            "난이도", list(quizlib.DIFFICULTIES), index=list(quizlib.DIFFICULTIES).index(quizlib.DEFAULT_DIFFICULTY),
            format_func=lambda k: quizlib.DIFFICULTIES[k][0], key="quiz_difficulty",
            help="문제를 만들 때 선생님께 주는 지시예요. 실제 체감 난이도는 조금 다를 수 있어요.",
        )
        scope = "전체 자료"
        if len(kb_sources) > 1:
            scope = st.selectbox("출제 범위", ["전체 자료", *kb_sources], key="quiz_scope")
        source = next(iter(kb_sources)) if len(kb_sources) == 1 else (None if scope == "전체 자료" else scope)
        unit = None  # 고른 단원 {"title", "level", "page_start", "page_end"} (없으면 자료 전체에서 출제)
        units = materials.outline(active.id, source, materials.get_password(active.id, source)) if source else []
        if units:  # 목차(단원)를 찾은 자료는 단원별로 낼 수 있다
            pick = st.selectbox(
                "단원", [None, *range(len(units))], key=f"quiz_unit_{source}",
                help="PDF의 책갈피·목차·제목 글자 크기로 찾은 단원이라 일부 틀릴 수 있어요. 쪽 범위가 겹치는 조각에서 출제해요.",
                format_func=lambda k: "전체" if k is None else
                f"{'　' * (units[k]['level'] - 1)}{units[k]['title']}  (p.{units[k]['page_start']}"
                f"{'' if units[k]['page_end'] == units[k]['page_start'] else '-' + str(units[k]['page_end'])})",
            )
            unit = None if pick is None else units[pick]
        if not settings.has_api_key:
            st.error(".env 에 GEMINI_API_KEY 가 없어서 문제를 만들 수 없어요.", icon=":material/key:")
        elif st.button("퀴즈 만들기", key="quiz_make", icon=":material/play_arrow:", type="primary"):
            pool = kb.chunks(source)
            if unit:
                pool = quizlib.trim_to_heading(quizlib.filter_by_pages(pool, unit["page_start"], unit["page_end"]), unit["title"])
            picks = quizlib.pick_passages(pool, int(n_questions))
            if not picks:
                st.error("이 단원에서 문제를 낼 글을 찾지 못했어요. 다른 단원이나 전체를 골라 주세요.")
                st.stop()
            progress = st.progress(0.0, text="문제를 만드는 중…")

            def tick(done: int, total: int) -> None:
                progress.progress(done / total, text=f"문제를 만드는 중… {done}/{total}")

            quiz_system = quizlib.quiz_system(
                difficulty, stylelib.style_block(stylelib.load_style(settings.teacher_settings_dir, active.id))
            )
            made, problems = quizlib.generate_quiz(
                picks, get_llm(settings.api_key, settings.model), on_progress=tick,
                system=quiz_system, workers=quizlib.MAX_PARALLEL,  # 문제를 동시에 만든다(순서대로면 문항 수만큼 오래 걸림)
            )
            progress.empty()
            if not made:
                st.error(problems[0] if problems else "문제를 만들지 못했어요. 다시 시도해 주세요.")
            else:
                ss.quiz = {
                    "teacher": active.id, "questions": [q.to_dict() for q in made], "round": 0,
                    "submitted": False, "selected": [], "draft": [], "skipped": len(picks) - len(made),
                    "difficulty": difficulty, "scope": unit["title"] if unit else (source or "전체 자료"),
                }
                quizlib.save_quiz(settings.quizzes_dir, active.id, ss.quiz)
                st.rerun()
        show_quiz_history()
    else:  # 2) 풀기 → 3) 채점 결과
        questions, submitted, rnd = quiz["questions"], quiz["submitted"], quiz["round"]
        result = quizlib.grade(questions, quiz["selected"]) if submitted else None
        diff_name = quizlib.DIFFICULTIES.get(quiz.get("difficulty"), quizlib.DIFFICULTIES[quizlib.DEFAULT_DIFFICULTY])[0]
        st.caption(
            f"{len(questions)}문제 · 난이도 {diff_name}" + (f" · 범위 {short_name(quiz['scope'], 40)}" if quiz.get("scope") else "")
            + (" · 틀린 문제만 다시 풀기" if quiz.get("retry") else "")
        )
        if quiz["skipped"]:
            st.caption(f"{quiz['skipped']}문제는 만들지 못해 {len(questions)}문제만 냈어요.")
        if result:
            pct = result.score / result.total if result.total else 0
            tone, cheer = (
                ("good", "아주 잘했어요") if pct >= 0.8 else ("mid", "조금만 더 하면 돼요") if pct >= 0.5 else ("low", "해설을 보며 복습해 봐요")
            )
            st.markdown(
                f'<div class="sb-score {tone}"><div class="num">{result.score}<small> / {result.total}</small></div>'
                f'<div><div class="msg">{result.total}문제 중 {result.score}문제 맞혔어요</div>'
                f'<div class="sub">{cheer}</div></div></div>',
                unsafe_allow_html=True,
            )
        selected: list[int | None] = []
        for i, q in enumerate(questions):
            with st.container(border=True):
                if result:
                    ok = result.correct[i]
                    skipped = i >= len(quiz["selected"]) or quiz["selected"][i] is None
                    st.markdown(
                        f'<span class="sb-badge {"ok" if ok else "bad"}">{"정답" if ok else "미응답" if skipped else "오답"}</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown(f"**{i + 1}. {q['question']}**")
                if not submitted:
                    saved = quiz.get("draft", [])
                    picked = st.radio(
                        "보기", list(range(len(q["choices"]))), key=f"quiz_{rnd}_{i}",
                        index=saved[i] if i < len(saved) else None,  # 저장된 내 답(처음 열 때만 쓰이고, 이후엔 화면 상태가 우선)
                        format_func=lambda k, q=q: f"{CIRCLED[k]} {q['choices'][k]}", label_visibility="collapsed",
                    )
                    selected.append(picked)
                    continue
                # 채점 뒤: 정답은 초록, 내가 고른 오답은 붉게. 색에만 기대지 않게 '정답' '내 답' 글자도 단다
                mine = quiz["selected"][i] if i < len(quiz["selected"]) else None
                rows = []
                for k, choice in enumerate(q["choices"]):
                    is_answer, is_mine = k == q["answer_index"], k == mine
                    cls = "ok" if is_answer else ("bad" if is_mine else "")
                    tag = "정답 · 내 답" if is_answer and is_mine else "정답" if is_answer else "내 답" if is_mine else ""
                    rows.append(
                        f'<div class="sb-opt {cls}"><span class="mark">{CIRCLED[k]}</span><span>{inline_md(choice)}</span>'
                        + (f'<span class="tag">{tag}</span>' if tag else "") + "</div>"
                    )
                st.markdown("".join(rows), unsafe_allow_html=True)
                if mine is None:
                    st.caption("고르지 않은 문제예요")
                if q["explanation"]:
                    st.markdown(f'<div class="sb-explain"><b>해설</b>  {inline_md(q["explanation"])}</div>', unsafe_allow_html=True)
                notes = q.get("choice_notes") or []  # 예전에 만든 퀴즈에는 없다
                if len(notes) == len(q["choices"]):
                    with st.expander("보기별 해설 (왜 맞고 왜 틀렸는지)"):
                        for k, note in enumerate(notes):
                            mark = "✅" if k == q["answer_index"] else "❌"
                            mine_tag = " · **내 답**" if mine == k else ""
                            st.markdown(f"{mark} {CIRCLED[k]} {q['choices'][k]}{mine_tag}  \n:gray[{note}]")
                pages = f"p.{q['page_start']}" if q["page_start"] == q["page_end"] else f"p.{q['page_start']}-{q['page_end']}"
                c_src, c_ask, c_open = st.columns([3, 2.1, 1.3], vertical_alignment="center")
                c_src.caption(f"근거 · {short_name(q['source'], 20)} {pages}")
                if c_ask.button(
                    "선생님께 더 묻기", key=f"quiz_ask_{rnd}_{i}", icon=":material/chat:", type="tertiary", use_container_width=True
                ):
                    ss.pending_question = quizlib.followup_question(q, quiz["selected"][i])
                    open_session(None)  # 새 대화로 열어 이 질문을 이어서 처리한다
                    st.rerun()
                if c_open.button(
                    "원문", key=f"quiz_open_{rnd}_{i}", icon=":material/description:", type="tertiary", use_container_width=True
                ):
                    show_original({
                        "citation": f"{q['source']} {pages}", "source": q["source"], "text": q["passage"],
                        "page_start": q["page_start"], "page_end": q["page_end"],
                    })
        if not submitted:
            if selected != quiz.get("draft", []):  # 풀던 중이라도 나갔다 오면 이어서 볼 수 있게 저장
                quiz["draft"] = selected
                quizlib.save_quiz(settings.quizzes_dir, active.id, quiz)
            n_picked = sum(s is not None for s in selected)
            st.progress(n_picked / len(questions), text=f"{n_picked}/{len(questions)}문제 선택")
            if st.button("제출하고 채점하기", key="quiz_submit", icon=":material/check:", type="primary", use_container_width=True):
                quiz["submitted"], quiz["selected"] = True, selected
                quizlib.save_quiz(settings.quizzes_dir, active.id, quiz)
                quizlib.add_history(
                    settings.quiz_history_dir, active.id, quizlib.grade(questions, selected),
                    quiz.get("difficulty", quizlib.DEFAULT_DIFFICULTY), quiz.get("scope", "전체 자료"), bool(quiz.get("retry")),
                )
                st.rerun()
        else:
            retry_state = quizlib.wrong_only({**quiz, "teacher": active.id})
            c_again, c_wrong, c_new = st.columns(3 if retry_state else 2)
            if c_again.button("같은 문제 다시", key="quiz_again", icon=":material/refresh:", use_container_width=True):
                quiz.update(round=rnd + 1, submitted=False, selected=[], draft=[])
                quizlib.save_quiz(settings.quizzes_dir, active.id, quiz)
                st.rerun()
            if retry_state and c_wrong.button(
                f"틀린 {len(retry_state['questions'])}문제만", key="quiz_wrong_only", icon=":material/replay:", use_container_width=True,
                help="틀린 문제만 남은 새 퀴즈로 바뀌어요(전체 문제로는 돌아갈 수 없어요)",
            ):
                ss.quiz = retry_state
                quizlib.save_quiz(settings.quizzes_dir, active.id, ss.quiz)
                st.rerun()
            if c_new.button("새 퀴즈", key="quiz_new", icon=":material/add:", type="primary", use_container_width=True):
                ss.quiz = None
                quizlib.delete_quiz(settings.quizzes_dir, active.id)
                st.rerun()
        show_quiz_history()

# ---------------------------------------------------------------- 메인: 레슨 (대화형 튜터, 설계: docs/10)
elif view == "lesson":
    lesson = ss.get("lesson")
    if not lesson or lesson["teacher"] != active.id:  # 다른 선생님으로 바뀌었거나 새로 들어옴 → 저장된 레슨을 불러온다
        lesson = ss.lesson = lessonlib.load_lesson(settings.lessons_dir, active.id)
    if not kb_sources:
        st.info("공부한 자료가 있어야 레슨을 할 수 있어요.")
        if st.button("자료 올리기", key="goto_setup", icon=":material/upload_file:", type="primary"):
            ss.view = "setup"
            st.rerun()
    elif lesson is None:  # 1) 단원 고르기
        st.markdown("#### 새 레슨")
        st.caption("단원을 고르면 선생님이 한 개념씩 설명하고, 질문하며 이끌어요.")
        lsource = next(iter(kb_sources)) if len(kb_sources) == 1 else st.selectbox("자료", list(kb_sources), key="lesson_source")
        lunits = materials.outline(active.id, lsource, materials.get_password(active.id, lsource))
        lchunks = kb.chunks(lsource)
        finished_units = lessonlib.done_titles(settings.lesson_progress_dir, active.id, lsource)
        if lunits:
            k = st.selectbox(
                "단원", range(len(lunits)), key=f"lesson_unit_{lsource}", index=None, placeholder="단원을 선택하세요",
                help="큰 단원(과목·장)보다 작은 단원(절·소주제)이 레슨하기 좋아요. ✅ 는 끝낸 단원이에요. "
                "선생님이 말할 때마다 Gemini를 한 번씩 불러서, 길게 할수록 비용이 조금 늘어요.",
                format_func=lambda k: f"{'✅ ' if lunits[k]['title'] in finished_units else ''}{'　' * (lunits[k]['level'] - 1)}"
                f"{lunits[k]['title']}  "
                f"(p.{lunits[k]['page_start']}{'' if lunits[k]['page_end'] == lunits[k]['page_start'] else '-' + str(lunits[k]['page_end'])})",
            )
            if k is None:
                st.stop()  # 단원을 고르기 전에는 아래(시작 버튼)를 그리지 않는다
            ltitle, lp1, lp2 = lunits[k]["title"], lunits[k]["page_start"], lunits[k]["page_end"]
        else:
            last_page = max((c.page_end for c in lchunks), default=1)
            st.caption("이 자료는 단원(목차)을 찾지 못했어요. 가르칠 쪽 범위를 골라 주세요.")
            c1, c2 = st.columns(2)
            lp1 = int(c1.number_input("시작 쪽", 1, last_page, 1, key="lesson_p1"))
            lp2 = int(c2.number_input("끝 쪽", 1, last_page, min(last_page, lp1 + 2), key="lesson_p2"))
            ltitle = f"p.{lp1}-{lp2}"
        picked, truncated = (
            lessonlib.pick_lesson_chunks(lchunks, lp1, lp2, ltitle if lunits else None) if lp1 <= lp2 else ([], False)
        )
        if truncated:
            st.warning(f"범위가 길어서 앞쪽 {len(picked)}조각만 교재로 써요. 더 작은 단원을 고르면 전부 다뤄요.")
        too_little = bool(picked) and not lessonlib.enough_text(picked)
        if too_little:
            st.warning(
                f"이 범위는 글이 너무 적어요(약 {sum(len(c.text) for c in picked):,}자). "
                "표지·목차 같은 쪽일 수 있어요. 더 넓은 단원이나 쪽 범위를 골라 주세요."
            )
        if not settings.has_api_key:
            st.error(".env 에 GEMINI_API_KEY 가 없어서 레슨을 할 수 없어요.", icon=":material/key:")
        elif st.button("레슨 시작", key="lesson_start", icon=":material/play_arrow:", type="primary", disabled=too_little):
            if not picked:
                st.error("이 범위에서 가르칠 글을 찾지 못했어요. 다른 단원이나 쪽 범위를 골라 주세요.")
            else:
                ss.pop("lesson_err", None)
                ss.lesson = lessonlib.new_lesson(active.id, lsource, ltitle, lp1, lp2, picked)
                lessonlib.save_lesson(settings.lessons_dir, active.id, ss.lesson)
                st.rerun()
    else:  # 2) 레슨 진행 (마지막 메시지가 내 말이면 선생님이 답할 차례)
        msgs = lesson["messages"]
        st.markdown(f"#### {lesson['title']}")
        st.caption(
            f"{short_name(lesson['source'], 40)} p.{lesson['page_start']}-{lesson['page_end']} · 교재 {len(lesson['passages'])}조각"
            " · 설명은 틀릴 수 있어요"
        )
        for m in msgs:
            if m.get("hidden"):
                continue
            with st.chat_message(m["role"], avatar=AVATARS["user" if m["role"] == "user" else "assistant"]):
                st.markdown(m["content"])
        user_text = st.chat_input("답을 쓰거나, 모르는 건 물어보세요", key="lesson_input", disabled=lesson["done"])
        if user_text and user_text.strip():
            msgs.append({"role": "user", "content": user_text.strip()})
            lessonlib.save_lesson(settings.lessons_dir, active.id, lesson)
            ss.pop("lesson_err", None)
            st.rerun()
        if msgs and msgs[-1]["role"] == "user":
            if ss.get("lesson_err"):
                st.error(ss.lesson_err)
                if st.button("다시 시도", key="lesson_retry", icon=":material/refresh:"):
                    ss.pop("lesson_err", None)
                    st.rerun()
            else:
                with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                    try:
                        lesson_style = stylelib.style_block(stylelib.load_style(settings.teacher_settings_dir, active.id))
                        reply = st.write_stream(get_llm(settings.api_key, settings.model).stream_answer(
                            msgs[-1]["content"], msgs[:-1][-MAX_HISTORY:],
                            context=lessonlib.context_of(lesson), system=lessonlib.LESSON_SYSTEM + lesson_style,
                        ))
                    except LLMError as e:
                        ss.lesson_err = str(e)
                        st.rerun()
                    text, finished = lessonlib.split_done(reply)
                    msgs.append({"role": "assistant", "content": text, "ts": now_iso()})
                    lesson["done"] = finished
                    lessonlib.save_lesson(settings.lessons_dir, active.id, lesson)
                    if finished:
                        lessonlib.mark_done(settings.lesson_progress_dir, active.id, lesson["source"], lesson["title"])
                    st.rerun()
        if lesson["done"]:
            # 이 기능을 넣기 전에 끝낸 레슨도 기록되게(이미 있으면 아무 일도 안 한다)
            lessonlib.mark_done(settings.lesson_progress_dir, active.id, lesson["source"], lesson["title"])
            st.success("레슨을 마쳤어요! 퀴즈로 복습해 보세요.")
            if st.button("퀴즈 풀러 가기", key="lesson_to_quiz", icon=":material/quiz:", type="primary"):
                ss.view = "quiz"
                st.rerun()
        c_export, c_new, _ = st.columns([1.5, 2, 3])
        c_export.download_button(
            "내보내기", exportlib.lesson_markdown(lesson, active.name),
            file_name=f"{exportlib.safe_filename('레슨 ' + lesson['title'], '레슨')}.md", mime="text/markdown", key="export_lesson",
            icon=":material/download:", type="tertiary", help="선생님 설명과 내 답을 마크다운(.md) 파일로 저장해요",
        )
        if c_new.button("다른 단원으로 새 레슨", key="lesson_new", icon=":material/add:", type="tertiary"):
            ss.lesson = None
            ss.pop("lesson_err", None)
            lessonlib.delete_lesson(settings.lessons_dir, active.id)
            st.rerun()

# ---------------------------------------------------------------- 메인: 자료 관리 (자료 넣기)
else:
    # 1) 지금 공부한 자료
    st.markdown("#### 공부한 자료")
    if kb_sources:
        for name, n in kb_sources.items():
            with st.container(border=True):
                c_name, c_open, c_del = st.columns([6, 1.6, 0.8], vertical_alignment="center")
                c_name.markdown(
                    f'<div class="sb-file">{esc(name if len(name) <= 46 else name[:45] + "…")}<small>{n}조각</small></div>',
                    unsafe_allow_html=True,
                )
                if c_open.button("열기", key=f"view_{name}", icon=":material/menu_book:", help="저장된 원본 PDF를 쪽별로 열람해요", use_container_width=True):
                    ss[f"viewer_page_{name}"] = 1
                    view_material(name)
                if c_del.button("", key=f"del_{name}", icon=":material/delete:", help=f"{name} 삭제"):
                    kb.delete_source(name)
                    materials.delete(active.id, name)
                    st.rerun()
    else:
        st.markdown('<div class="sb-empty">아직 없어요. 아래에서 PDF를 올려 저장하면 이 선생님이 그 자료로 공부해요.</div>', unsafe_allow_html=True)

    if saved_names := ss.get("kb_saved"):  # 화면을 떠날 때까지 남겨 둔다(버튼은 다음 실행에도 그려져야 눌림이 먹는다)
        what = f"'{short_name(saved_names[0], 40)}'" if len(saved_names) == 1 else f"자료 {len(saved_names)}개"
        st.success(f"{what} 저장 완료! 이제 {active.name}에게 물어볼 수 있어요.")
        if st.button("대화하러 가기", key="start_chat", icon=":material/chat:", type="primary"):
            ss.pop("kb_saved", None)
            ss.view = "chat"
            st.rerun()

    # 2) 자료 추가: 올리기 → 확인 → 저장
    st.markdown("#### 자료 추가")
    st.caption("PDF를 올리면 미리보기를 보여주고, 저장하면 검색할 수 있게 돼요.")
    uploaded_files = st.file_uploader(
        "PDF 파일", type=["pdf"], accept_multiple_files=True, key=f"uploader_{active.id}", label_visibility="collapsed",
    )
    with st.expander("조각 크기 설정", icon=":material/tune:"):
        max_chars = st.number_input("조각 최대 글자 수", 100, 4000, settings.chunk_max_chars, 50)
        overlap = st.number_input(
            "겹치는 글자 수", 0, 1000, settings.chunk_overlap, 10,
            help="겹치게 나누면 문장이 조각 경계에서 끊겨도 문맥이 이어져요. 기본값을 권해요.",
        )

    ready: list[tuple] = []  # 저장할 수 있는 파일: (문서, 원본 바이트, 비밀번호, 조각들)
    seen_names: set[str] = set()
    for f in uploaded_files or []:
        data, name = f.getvalue(), f.name
        with st.container(border=True):
            st.markdown(f"**{name if len(name) <= 46 else name[:45] + '…'}**")
            if name in seen_names:  # 같은 이름은 나중 것이 앞 것을 덮어쓰게 되므로 한 번만 받는다
                st.warning("같은 이름의 파일이 이미 목록에 있어서 이 파일은 건너뛰어요.")
                continue
            seen_names.add(name)
            password = ""
            if protected_cached(data):
                password = ask_password(
                    "PDF 비밀번호", f"upload_pw_{f.file_id}",
                    help="근거 원문을 다시 열 때 묻지 않도록 이 컴퓨터(data/ 폴더)에 기억해 둡니다.",
                )
            try:
                doc = parse_cached(data, name, password)
            except PasswordRequired:
                st.info("암호가 걸린 PDF예요. 위에 비밀번호를 입력하고 확인을 누르세요.")
                continue
            except (WrongPassword, PDFParseError) as e:
                st.error(str(e))
                continue
            if doc.is_empty:
                st.warning("텍스트를 추출하지 못했어요. 스캔본·이미지 PDF는 지원하지 않아요.")
                continue
            try:
                chunks = chunk_document(doc, int(max_chars), int(overlap))
            except ValueError as e:
                st.error(str(e))
                continue
            c1, c2, c3 = st.columns(3)
            c1.metric("전체 페이지", doc.total_pages)
            c2.metric("추출 글자 수", f"{doc.total_chars:,}")
            c3.metric("조각 수", len(chunks))
            if doc.empty_pages:
                st.caption(f"텍스트가 없는 페이지 {len(doc.empty_pages)}개: {doc.empty_pages}")
            with st.expander("앞쪽 조각 5개 미리보기"):
                for c in chunks[:5]:
                    st.markdown(f"**#{c.index} · p.{c.page_start}-{c.page_end} · {len(c.text)}자**")
                    st.text(c.text)
            ready.append((doc, data, password, chunks))

    if ready:
        n_files = len(uploaded_files or [])
        label = "이 선생님에게 저장" if len(ready) == 1 else f"{len(ready)}개 모두 저장"
        if len(ready) < n_files:
            st.caption(f"{n_files}개 중 {len(ready)}개만 저장할 수 있어요. 나머지는 위 안내를 확인해 주세요.")
        if st.button(label, type="primary", key="save_doc", icon=":material/save:", use_container_width=True):
            progress = st.progress(0.0, text="임베딩 후 저장하는 중... (처음 한 번은 모델 내려받기로 몇 분 걸릴 수 있어요)")
            saved: list[str] = []
            for i, (doc, data, password, chunks) in enumerate(ready, start=1):
                progress.progress((i - 1) / len(ready), text=f"저장하는 중… {i}/{len(ready)} · {short_name(doc.name, 30)}")
                materials.save(active.id, doc.name, data)  # 근거 원문 보기용 사본
                kb.add_document(chunks)
                if password:
                    materials.save_password(active.id, doc.name, password)
                saved.append(doc.name)
            progress.empty()
            ss.kb_saved = saved
            st.rerun()

    st.divider()
    with st.popover("선생님 삭제", icon=":material/delete:", type="tertiary"):
        st.warning(f"'{active.name}' 선생님과 저장된 자료·대화가 모두 삭제돼요.")
        if st.button("정말 삭제", key="confirm_delete_teacher"):
            store.delete(active.id)
            chat_store.delete_all(active.id)
            materials.delete_teacher(active.id)
            quizlib.delete_quiz(settings.quizzes_dir, active.id)
            quizlib.delete_history(settings.quiz_history_dir, active.id)
            lessonlib.delete_lesson(settings.lessons_dir, active.id)
            lessonlib.delete_progress(settings.lesson_progress_dir, active.id)
            stylelib.delete_style(settings.teacher_settings_dir, active.id)
            select_teacher(None)
