#!/bin/bash
# 슬라이드 강의자료(UX 사고와 AI 크리에이션)로 검색·청크 크기를 평가합니다. 약 1분. 결과: experiments/embedding_compare/results_chunking_ux/
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate
mkdir -p experiments/embedding_compare/results_chunking_ux
python experiments/embedding_compare/compare_chunking.py --materials ux --out experiments/embedding_compare/results_chunking_ux 2>&1 | tee experiments/embedding_compare/results_chunking_ux/run.log
echo "=== 끝 ===" | tee -a experiments/embedding_compare/results_chunking_ux/run.log
