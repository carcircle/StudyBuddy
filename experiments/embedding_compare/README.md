# 임베딩 모델 비교 실험 (2026-11-12)

- 대상: SQLD 요약노트로 만든 청크 46개(800자/겹침 100), 질문 14개. '관련 청크'는 `questions.py`의 키워드로 자동 판정.
- 순서: `dump_chunks.py` 로 청크 추출 → `eval_model.py <모델> <결과.json>` (sentence-transformers 필요) → `results/` 에 저장.
- `eval_model.py` 는 청크를 `/tmp/sqld_chunks.json` 에서 읽는다(경로는 상단에서 바꿀 수 있음). 결과 해석은 `docs/09_임베딩_모델_비교.md`.

---

## v2 비교 (2026-11-12) — arctic-ko vs Qwen3-Embedding-4B

- 대상: SQLD 요약노트 청크 46개 × 질문 38개(`questions_sqld.py`). 질문 유형 E(자료 표현 그대로, 8) / P(바꿔 말하기·동의어, 12) / C(개념·여러 청크, 18).
- 정답 청크는 사람이 청크를 읽고 정한 번호이며, 실행 때 '정답 청크에 이 문구가 있어야 함' 검사로 번호가 어긋나지 않았는지 확인한다(어긋나면 중단).
- `compare_models.py` 는 모델마다 별도 프로세스로 돌려 최대 메모리를 따로 재고, 결과를 `results_v2/<모델>.json` + `results_v2/summary.md` 로 쓴다. `data/chroma` 는 임시 복사본으로만 읽고 앱 코드·`.env`·저장된 자료는 건드리지 않는다.
- 모델: e5-small(현재) / arctic-ko / qwen3-4b (선택: bge-m3, kure-v1, pixie-rune).
- 이 파일의 해석 한계: 정답 라벨은 키워드가 아니라 읽고 정한 것이지만 질문 38개는 여전히 적은 표본이므로 1~2문항 차이는 의미 없음.

### v2 추가 — ADsP·빅분기 자료로 확인 (2026-11-12)

- `questions_adsp.py`(ADsP 요약노트, 청크 52개) / `questions_bigdata.py`(빅분기 요약노트, 청크 82개): 각 40문항(E 8 / P 14 / C 18). 정답 청크는 Claude가 청크를 읽고 지정, 문구 검사로 번호 정합성 확인.
- 빅분기 질문은 ADsP와 겹치는 주제(회귀·통계)를 피하고 이 자료에만 있는 주제(비식별 모델, 하둡·저장소, 변수 선택, 딥러닝, 시각화) 위주.
- 세 자료 한 번에: `python experiments/embedding_compare/compare_models.py --material all`
  (자료 하나만: `--material adsp`, 결과는 자료별 폴더 `results_v2`(sqld) / `results_v2_adsp` / `results_v2_bigdata`).
