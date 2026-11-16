"""청크 크기 재평가 — 지금 쓰는 임베딩 모델(Qwen3)로 청크 크기를 바꿔 가며 같은 질문 118개를 다시 평가 (차원 님 PC에서 실행).

배경: 청크 800자/겹침 100은 e5-small 입력 한도(512토큰)에 맞춘 임시값이었다. Qwen3 는 입력 한도가 훨씬 커서
(32,768토큰) 더 큰 청크도 잘리지 않는다. 그래서 크기별로 검색이 얼마나 정확한지 다시 잰다.

사용 (프로젝트 폴더에서, 가상환경을 켠 상태로, 앱은 꺼도 켜도 상관없지만 메모리 때문에 끄는 것을 권장):
    python experiments/embedding_compare/compare_chunking.py
    python experiments/embedding_compare/compare_chunking.py --sizes 800/100 1200/150     # 크기를 직접 지정
    python experiments/embedding_compare/compare_chunking.py --fake                       # 모델 없이 동작만 확인(결과는 의미 없음)

- 저장된 선생님 자료(data/materials 의 원본 PDF)를 다시 파싱·청킹해서 임시로 임베딩한다. data/chroma 와 앱 설정은 건드리지 않는다.
- 정답 판정: 질문 파일의 '정답 문구'가 들어 있는 청크가 정답이다(청크 번호는 크기마다 달라서 문구로 찾는다).
  · 적중 = 정답 청크가 상위 4개에 있음  · 답 전체 = 정답 문구를 전부 상위 4개 안에서 찾을 수 있음
  · 문구가 청크 경계에 걸려 어느 청크에도 없으면 그 문구는 판정에서 뺀다.
- 검색은 앱 기본값(의미+키워드 합치기)과 의미 검색만, 두 가지를 같이 잰다. 결과: results_chunking/summary.md
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from studybuddy.chunker import chunk_document  # noqa: E402
from studybuddy.keyword import BM25, rank_by_score, rrf_fuse  # noqa: E402
from studybuddy.knowledge_base import CANDIDATES, KEYWORD_WEIGHT  # noqa: E402
from studybuddy.materials import MaterialStore  # noqa: E402
from studybuddy.pdf_loader import parse_pdf  # noqa: E402

MATERIALS = {  # 자료 이름: (선생님 id, 질문 파일, 저장된 청크 수(800/100), PDF 파일명(선생님 폴더에 PDF 가 여러 개일 때만))
    "sqld": ("teacher-4ed4625d", "questions_sqld", 46, None),
    "adsp": ("teacher-04d0d5d5", "questions_adsp", 52, None),
    "bigdata": ("teacher-d25616e8", "questions_bigdata", 82, None),
    "ux": ("teacher-01eb4320", "questions_ux", 27, "(11주차) UX 사고와 AI 크리에이션.pdf"),  # 슬라이드 형태 강의자료
}
DEFAULT_SIZES = ["500/60", "800/100", "1200/150", "1600/200", "2400/300"]
TOP = 4


class FakeEmbedder:
    """동작 확인용(모델 없이): 글자 두 개 조합을 해시한 벡터. 성능 평가에는 쓰지 말 것."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 256
        t = text.replace(" ", "")
        for a, b in zip(t, t[1:]):
            v[(ord(a) * 31 + ord(b)) % 256] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def load_doc(material: str, data_dir: Path):
    teacher_id, _, _, filename = MATERIALS[material]
    store = MaterialStore(data_dir / "materials")
    if filename:
        path = data_dir / "materials" / teacher_id / filename
        if not path.is_file():
            sys.exit(f"{path} 가 없습니다.")
    else:
        files = sorted(p for p in (data_dir / "materials" / teacher_id).glob("*.pdf"))
        if len(files) != 1:
            sys.exit(f"{teacher_id}: PDF 가 {len(files)}개입니다(1개여야 함). 질문 파일은 한 권 기준입니다.")
        path = files[0]
    pw = store.get_password(teacher_id, path.name)  # 저장된 비밀번호가 있으면 자동으로 씀(출력하지 않음)
    return parse_pdf(path.read_bytes(), name=path.name, password=pw)


def evaluate(chunks, questions, embedder, qvecs):
    texts = [c.text for c in chunks]
    P = np.asarray(embedder.embed_passages(texts), dtype=np.float32)
    bm = BM25(texts)
    rows = []
    for (typ, q, rel), qv in zip(questions, qvecs):
        phrases = list(rel.values())
        present = [p for p in phrases if any(p in t for t in texts)]
        if not present:
            continue  # 문구가 청크 경계에 걸려 어디에도 없음 → 판정 불가
        relevant = {i for i, t in enumerate(texts) if any(p in t for p in present)}
        dist = 1 - P @ qv
        order = [int(i) for i in np.argsort(dist)]
        hybrid = rrf_fuse(order[:CANDIDATES], rank_by_score(bm.scores(q))[:CANDIDATES], weight=KEYWORD_WEIGHT)
        row = {"type": typ, "q": q}
        for name, rank in (("hybrid", hybrid), ("vector", order)):
            first = next((r + 1 for r, i in enumerate(rank) if i in relevant), 999)
            top = rank[:TOP]
            covered = all(any(p in texts[i] for i in top) for p in present)
            row[name] = {"first": first, "covered": covered, "chars": sum(len(texts[i]) for i in top)}
        rows.append(row)
    return rows


def summarize(rows, name):
    n = len(rows)
    r = [x[name] for x in rows]
    return {
        "n": n,
        "hit@1": sum(x["first"] <= 1 for x in r), "hit@4": sum(x["first"] <= TOP for x in r),
        "mrr": round(float(np.mean([1 / x["first"] for x in r])), 3),
        "covered@4": sum(x["covered"] for x in r), "avg_chars": int(np.mean([x["chars"] for x in r])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=DEFAULT_SIZES, help="글자수/겹침 형식. 예: 800/100")
    ap.add_argument("--materials", nargs="+", default=list(MATERIALS), choices=list(MATERIALS))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--fake", action="store_true", help="모델 없이 동작만 확인")
    ap.add_argument("--out", default=str(HERE / "results_chunking"))
    args = ap.parse_args()
    sizes = [tuple(int(x) for x in s.split("/")) for s in args.sizes]

    if args.fake:
        embedder, model_name = FakeEmbedder(), "fake(동작 확인용)"
    else:
        from studybuddy.config import load_settings
        from studybuddy.embedder import Embedder

        model_name = load_settings().embedding_model
        t0 = time.time()
        embedder = Embedder(model_name)
        print(f"임베딩 모델: {model_name}", flush=True)

    per_mat: dict[tuple, list] = {}
    all_rows: dict[tuple, list] = {s: [] for s in sizes}
    counts: dict[tuple, dict] = {s: {} for s in sizes}
    for mat in args.materials:
        teacher_id, qmod, stored_chunks, _ = MATERIALS[mat]
        questions = importlib.import_module(qmod).QUESTIONS
        doc = load_doc(mat, Path(args.data_dir))
        qvecs = [np.asarray(embedder.embed_query(q), dtype=np.float32) for _, q, _ in questions]
        for (mx, ov) in sizes:
            t0 = time.time()
            chunks = chunk_document(doc, mx, ov)
            if (mx, ov) == (800, 100) and len(chunks) != stored_chunks:
                print(f"  ! {mat}: 800/100 청크가 {len(chunks)}개(저장본 {stored_chunks}개) — 자료·설정이 달라졌는지 확인하세요", flush=True)
            rows = evaluate(chunks, questions, embedder, qvecs)
            all_rows[(mx, ov)] += rows
            per_mat[(mat, (mx, ov))] = rows
            counts[(mx, ov)][mat] = len(chunks)
            h = summarize(rows, "hybrid")
            print(f"[{mat} {mx}/{ov}] 청크 {len(chunks)}개  적중@4 {h['hit@4']}/{h['n']}  1순위 {h['hit@1']}  MRR {h['mrr']}  "
                  f"답 전체 {h['covered@4']}/{h['n']}  ({time.time() - t0:.0f}초)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# 청크 크기 재평가 ({model_name})", "",
             "| 크기(글자/겹침) | 청크 수 | 적중 상위4 | 1순위 | MRR | 답 전체 상위4 | LLM 에 가는 글자(평균) | 의미만: 적중 상위4 | 의미만: 답 전체 |",
             "|---|---|---|---|---|---|---|---|---|"]
    detail = {}
    for s in sizes:
        rows = all_rows[s]
        if not rows:
            continue
        h, v = summarize(rows, "hybrid"), summarize(rows, "vector")
        lines.append(f"| {s[0]}/{s[1]} | {sum(counts[s].values())} | {h['hit@4']}/{h['n']} | {h['hit@1']}/{h['n']} | {h['mrr']} | "
                     f"{h['covered@4']}/{h['n']} | {h['avg_chars']} | {v['hit@4']}/{v['n']} | {v['covered@4']}/{v['n']} |")
        detail[f"{s[0]}/{s[1]}"] = {"hybrid": h, "vector": v, "chunks": counts[s], "rows": rows}
    if len(args.materials) > 1:  # 자료별로도 나눠서 보여 준다(자료 종류에 따라 결과가 다른지 확인)
        for mat in args.materials:
            lines += ["", f"### 자료별: {mat}", "",
                      "| 크기(글자/겹침) | 청크 수 | 적중 상위4 | 1순위 | MRR | 답 전체 상위4 | 의미만: 적중 상위4 |", "|---|---|---|---|---|---|---|"]
            for s in sizes:
                rows = per_mat.get((mat, s))
                if rows:
                    h, v = summarize(rows, "hybrid"), summarize(rows, "vector")
                    lines.append(f"| {s[0]}/{s[1]} | {counts[s][mat]} | {h['hit@4']}/{h['n']} | {h['hit@1']}/{h['n']} | {h['mrr']} | "
                                 f"{h['covered@4']}/{h['n']} | {v['hit@4']}/{v['n']} |")
    lines += ["", "- 적중 = 정답 문구가 든 청크가 상위 4개에 있음 / 답 전체 = 정답 문구를 전부 상위 4개 안에서 찾을 수 있음(여러 청크에 걸친 답까지).",
              "- 'LLM 에 가는 글자' = 상위 4개 청크 글자 수 평균. 클수록 Gemini 입력 비용·답변 지연이 늘고 잡음도 늘 수 있다."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1))
    print("\n" + "\n".join(lines))
    print(f"\n요약표: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
