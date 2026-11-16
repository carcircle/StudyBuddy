"""임베딩 모델 비교 v2 — SQLD 요약노트 청크 46개 × 질문 38개 (차원 님 PC에서 실행하는 용도).

사용 (프로젝트 폴더에서, 가상환경을 켠 상태로):
    python experiments/embedding_compare/compare_models.py                       # 기본: e5-small arctic-ko qwen3-4b
    python experiments/embedding_compare/compare_models.py --models arctic-ko    # 하나만
    python experiments/embedding_compare/compare_models.py --models e5-small arctic-ko qwen3-4b bge-m3 kure-v1 pixie-rune

- 모델은 한 개씩 별도 프로세스로 돌린다 → 모델마다 최대 메모리를 따로 잴 수 있고, 끝나면 메모리가 반환된다.
- data/chroma 는 임시 폴더로 복사해서 읽는다(원본은 건드리지 않음). 앱 코드·.env·저장된 선생님 자료도 바꾸지 않는다.
- 결과: experiments/embedding_compare/results_v2/<모델>.json 과 summary.md
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))  # 앱이 쓰는 키워드 검색 코드(studybuddy/keyword.py)를 그대로 가져다 쓴다
import importlib  # noqa: E402

# 자료(선생님)별 설정: Chroma 컬렉션 이름, 질문 파일, 결과 폴더
MATERIALS = {
    "sqld": dict(collection="teacher-4ed4625d", questions="questions_sqld", out="results_v2"),
    "adsp": dict(collection="teacher-04d0d5d5", questions="questions_adsp", out="results_v2_adsp"),
    "bigdata": dict(collection="teacher-d25616e8", questions="questions_bigdata", out="results_v2_bigdata"),
}
QUESTIONS: list = []


def use_material(key: str) -> None:
    QUESTIONS[:] = importlib.import_module(MATERIALS[key]["questions"]).QUESTIONS

# q_prompt: 모델 카드가 정한 '질문용 프롬프트 이름'(sentence-transformers 설정에 들어 있음). 없으면 q_prefix 를 직접 붙인다.
MODELS = {
    "e5-small": dict(name="intfloat/multilingual-e5-small", q_prefix="query: ", d_prefix="passage: ", dtype="float32"),
    "bge-m3": dict(name="BAAI/bge-m3", dtype="float32"),
    "kure-v1": dict(name="nlpai-lab/KURE-v1", dtype="float32"),
    "arctic-ko": dict(name="dragonkue/snowflake-arctic-embed-l-v2.0-ko", q_prompt="query", dtype="float32"),
    "pixie-rune": dict(name="telepix/PIXIE-Rune-v1.0", q_prompt="query", dtype="float32"),
    "qwen3-4b": dict(name="Qwen/Qwen3-Embedding-4B", q_prompt="query", left_pad=True, dtype="float16", batch=4),
}
DEFAULT_MODELS = ["e5-small", "arctic-ko", "qwen3-4b"]


# ------------------------------------------------------------------ 데이터
def load_chunks(chroma_dir: Path, collection: str) -> list[str]:
    import chromadb

    tmp = Path(tempfile.mkdtemp(prefix="chroma_copy_"))
    try:
        shutil.copytree(chroma_dir, tmp / "c")
        col = chromadb.PersistentClient(path=str(tmp / "c")).get_collection(collection)
        r = col.get(include=["documents", "metadatas"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows = sorted(zip(r["ids"], r["documents"], r["metadatas"]), key=lambda x: (x[2]["page_start"], x[0]))
    return [d for _, d, _ in rows]


def check_anchors(chunks: list[str]) -> None:
    """질문 파일의 '정답 청크에 있어야 할 문구'가 실제 청크에 있는지 확인. 청크가 바뀌어 번호가 어긋났으면 여기서 멈춘다."""
    bad = []
    for n, (_, q, rel) in enumerate(QUESTIONS):
        for i, phrase in rel.items():
            if i >= len(chunks) or phrase not in chunks[i]:
                bad.append((n, q, i, phrase))
    if bad:
        for b in bad[:10]:
            print("정답 청크 불일치:", b)
        sys.exit(f"청크 {len(chunks)}개 중 {len(bad)}건이 질문 파일과 맞지 않습니다. 청크 설정(800/100)과 컬렉션 이름(--collection)을 확인하세요.")


# ------------------------------------------------------------------ 한 모델 평가
def peak_mem_gb() -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / (1024**3) if platform.system() == "Darwin" else rss / (1024**2)
    out = {"peak_rss_gb": round(rss_gb, 2)}
    try:
        import torch

        if torch.backends.mps.is_available():
            out["mps_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1024**3, 2)
        elif torch.cuda.is_available():
            out["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    except Exception:
        pass
    return out


def build_model(spec: dict, device: str | None, dtype: str):
    import torch
    from sentence_transformers import SentenceTransformer

    kw: dict = {}
    if dtype != "float32":
        kw["model_kwargs"] = {"torch_dtype": getattr(torch, dtype)}
    if spec.get("left_pad"):  # Qwen3 는 마지막 토큰을 쓰므로 왼쪽 패딩이 필요
        try:
            return SentenceTransformer(spec["name"], device=device, processor_kwargs={"padding_side": "left"}, **kw)
        except TypeError:  # 구버전 sentence-transformers
            return SentenceTransformer(spec["name"], device=device, tokenizer_kwargs={"padding_side": "left"}, **kw)
    return SentenceTransformer(spec["name"], device=device, **kw)


def encode_all(model, spec: dict, chunks: list[str], queries: list[str], batch: int):
    q_prompt = spec.get("q_prompt")
    t0 = time.time()
    P = model.encode([spec.get("d_prefix", "") + c for c in chunks], batch_size=batch,
                     normalize_embeddings=True, show_progress_bar=False)
    t_embed = time.time() - t0
    if q_prompt:
        if q_prompt not in (model.prompts or {}):
            sys.exit(f"{spec['name']}: 질문용 프롬프트 '{q_prompt}' 가 모델 설정에 없습니다(그대로 쓰면 성능이 조용히 떨어짐). 모델 카드를 확인하세요.")
        Q = model.encode(queries, prompt_name=q_prompt, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    else:
        Q = model.encode([spec.get("q_prefix", "") + q for q in queries], batch_size=batch,
                         normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(P, dtype=np.float32), np.asarray(Q, dtype=np.float32), t_embed


def run_one(key: str, args) -> None:
    spec = MODELS[key]
    use_material(args.material)
    chunks = load_chunks(Path(args.chroma_dir), args.collection or MATERIALS[args.material]["collection"])
    check_anchors(chunks)
    queries = [q for _, q, _ in QUESTIONS]
    batch = args.batch_size or spec.get("batch", 8)
    dtype = args.dtype or spec["dtype"]

    t0 = time.time()
    model = build_model(spec, args.device, dtype)
    t_load = time.time() - t0
    P, Q, t_embed = encode_all(model, spec, chunks, queries, batch)
    if not (np.isfinite(P).all() and np.isfinite(Q).all()):
        print(f"[{key}] {dtype} 에서 계산이 깨졌습니다(NaN/inf) → float32 로 다시 계산합니다.")
        del model
        dtype = "float32"
        model = build_model(spec, args.device, dtype)
        P, Q, t_embed = encode_all(model, spec, chunks, queries, batch)
    device = str(model.device)

    from studybuddy.keyword import BM25, rank_by_score, rrf_fuse
    from studybuddy.knowledge_base import CANDIDATES, KEYWORD_WEIGHT

    bm25 = BM25(chunks)
    dist = 1 - Q @ P.T
    results = []
    for qi, (typ, q, rel) in enumerate(QUESTIONS):
        order = np.argsort(dist[qi])
        pos = {int(c): r + 1 for r, c in enumerate(order)}
        ranks = {int(i): pos[int(i)] for i in rel}
        ds = dist[qi][order]
        # 앱의 '의미+키워드 합치기'와 같은 규칙으로 다시 줄 세운 순위(hybrid_*)
        fused = rrf_fuse([int(c) for c in order[:CANDIDATES]], rank_by_score(bm25.scores(q))[:CANDIDATES], weight=KEYWORD_WEIGHT)
        hpos = {c: r + 1 for r, c in enumerate(fused)}
        hranks = {int(i): hpos.get(int(i), 999) for i in rel}
        results.append({
            "hybrid_ranks": hranks, "hybrid_best_rank": min(hranks.values()),
            "type": typ, "q": q, "relevant": sorted(map(int, rel)), "ranks": ranks, "best_rank": min(ranks.values()),
            "recall@4": sum(r <= 4 for r in ranks.values()) / len(ranks),
            "top4": [int(x) for x in order[:4]], "top1_dist": float(ds[0]), "d12_dist": float(ds[11]),
        })

    def agg(rs, field="best_rank"):
        n = len(rs)
        return {
            "n": n,
            "hit@1": sum(r[field] <= 1 for r in rs), "hit@4": sum(r[field] <= 4 for r in rs),
            "hit@8": sum(r[field] <= 8 for r in rs),
            "mrr": round(float(np.mean([1 / r[field] for r in rs])), 3),
            "recall@4": round(float(np.mean([r["recall@4"] for r in rs])), 3),
        }

    summary = {
        "key": key, "model": spec["name"], "device": device, "dtype": dtype, "dim": int(P.shape[1]),
        "max_seq_length": getattr(model, "max_seq_length", None),
        "load_sec": round(t_load, 1), "embed_sec": round(t_embed, 1), "n_chunks": len(chunks),
        "spread_top1_to_12th": round(float(np.mean([r["d12_dist"] - r["top1_dist"] for r in results])), 3),
        **peak_mem_gb(), "all": agg(results), "hybrid": agg(results, "hybrid_best_rank"),
        "by_type": {t: agg([r for r in results if r["type"] == t]) for t in "EPC"},
    }
    out = Path(args.out or HERE / MATERIALS[args.material]["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1))
    a = summary["all"]
    h = summary["hybrid"]
    print(f"[{key}] 의미+키워드: hit@1 {h['hit@1']}/{h['n']}  hit@4 {h['hit@4']}/{h['n']}  MRR {h['mrr']}")
    print(f"[{key}] hit@1 {a['hit@1']}/{a['n']}  hit@4 {a['hit@4']}/{a['n']}  MRR {a['mrr']}  "
          f"로드 {summary['load_sec']}s  저장(청크 {len(chunks)}개) {summary['embed_sec']}s  최대메모리 {summary['peak_rss_gb']}GB  [{device}, {dtype}]")


# ------------------------------------------------------------------ 요약표
def write_summary(out: Path, title: str) -> None:
    rows = []
    for f in sorted(out.glob("*.json")):
        d = json.loads(f.read_text())
        rows.append((d["summary"], d["results"]))
    if not rows:
        return
    lines = [f"# 임베딩 모델 비교 v2 결과 ({title})", "",
             "| 모델 | 1순위 | 상위4 | 상위8 | MRR | 쉬운(E) 상위4 | 바꿔말하기(P) 상위4 | 개념(C) 상위4 | 거리 벌어짐 | 저장(초) | 최대메모리(GB) | 장치/정밀도 | 의미+키워드 1순위 | 의미+키워드 상위4 | 의미+키워드 MRR |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, _ in rows:
        a, t = s["all"], s["by_type"]
        mem = s.get("mps_allocated_gb") or s.get("cuda_peak_gb") or s["peak_rss_gb"]
        lines.append(f"| {s['key']} | {a['hit@1']}/{a['n']} | {a['hit@4']}/{a['n']} | {a['hit@8']}/{a['n']} | {a['mrr']} | "
                     f"{t['E']['hit@4']}/{t['E']['n']} | {t['P']['hit@4']}/{t['P']['n']} | {t['C']['hit@4']}/{t['C']['n']} | "
                     f"{s['spread_top1_to_12th']} | {s['embed_sec']} | {mem} | {s['device']}/{s['dtype']} | "
                     + (f"{s['hybrid']['hit@1']}/{s['hybrid']['n']} | {s['hybrid']['hit@4']}/{s['hybrid']['n']} | {s['hybrid']['mrr']} |"
                        if 'hybrid' in s else "- | - | - |"))  # 이전 실행 결과(hybrid 항목 없음)는 빈칸
    lines += ["", "## 상위 4개 밖이었던 질문 (정답 청크의 순위)", ""]
    for s, rs in rows:
        miss = [r for r in rs if r["best_rank"] > 4]
        lines.append(f"- **{s['key']}** ({len(miss)}개)")
        for r in miss:
            lines.append(f"  - [{r['type']}] {r['q']} → 순위 {r['ranks']}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\n요약표: {out / 'summary.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--material", default="sqld", choices=list(MATERIALS) + ["all"],
                    help="어느 자료로 평가할지: sqld / adsp / bigdata / all(세 자료 모두)")
    ap.add_argument("--chroma-dir", default=str(ROOT / "data" / "chroma"))
    ap.add_argument("--collection", default=None, help="(선택) 자료의 Chroma 컬렉션 이름을 직접 지정")
    ap.add_argument("--out", default=None, help="(선택) 결과 폴더를 직접 지정")
    ap.add_argument("--device", default=None, help="비우면 자동(mps/cuda/cpu)")
    ap.add_argument("--dtype", default=None, help="모델 기본값을 덮어쓰기: float32 / float16 / bfloat16")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--worker", action="store_true", help="(내부용) 한 모델만 이 프로세스에서 실행")
    args = ap.parse_args()

    if args.worker:
        run_one(args.models[0], args)
        return
    for mat in (list(MATERIALS) if args.material == "all" else [args.material]):
        out = args.out or str(HERE / MATERIALS[mat]["out"])
        print(f"\n########## 자료: {mat} → {out}", flush=True)
        for key in args.models:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--models", key, "--material", mat,
                   "--chroma-dir", args.chroma_dir, "--out", out]
            for flag, val in (("--collection", args.collection), ("--device", args.device),
                              ("--dtype", args.dtype), ("--batch-size", args.batch_size)):
                if val:
                    cmd += [flag, str(val)]
            print(f"\n=== {key} ({MODELS[key]['name']}) ===", flush=True)
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"[{key}] 실패(코드 {r.returncode}) — 다음 모델로 넘어갑니다.")
        use_material(mat)
        write_summary(Path(out), f"{mat} 자료, 질문 {len(QUESTIONS)}개")


if __name__ == "__main__":
    main()
