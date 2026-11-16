#!/bin/bash
# 청크 크기 비교를 돌리고 결과를 experiments/embedding_compare/results_chunking/ 에 저장합니다. 끝나면 창을 닫아도 됩니다.
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate
mkdir -p experiments/embedding_compare/results_chunking
python experiments/embedding_compare/compare_chunking.py 2>&1 | tee experiments/embedding_compare/results_chunking/run.log
echo "=== 끝 ===" | tee -a experiments/embedding_compare/results_chunking/run.log
