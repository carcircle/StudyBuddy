#!/bin/bash
# 더블클릭하면 터미널이 열리고 StudyBuddy 앱이 켜집니다. 끄려면 이 창에서 Ctrl+C.
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate
streamlit run app.py
