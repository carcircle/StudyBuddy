"""저장된 선생님(Chroma 컬렉션)의 청크 텍스트를 JSON 으로 뽑는다. 다른 임베딩 모델로 같은 청크를 다시 임베딩해 비교하기 위한 준비 단계.
사용: python dump_chunks.py <컬렉션이름 예: teacher-4ed4625d> <출력.json>   (data/chroma 는 읽기만 한다)"""
import json, sys
import chromadb

name, out = sys.argv[1], sys.argv[2]
col = chromadb.PersistentClient("../../data/chroma").get_collection(name)
r = col.get(include=["documents", "metadatas"])
rows = sorted(zip(r["ids"], r["documents"], r["metadatas"]), key=lambda x: (x[2]["page_start"], x[0]))
json.dump([{"id": i, "text": d, "meta": m} for i, d, m in rows], open(out, "w"), ensure_ascii=False)
print(len(rows), "chunks ->", out)
