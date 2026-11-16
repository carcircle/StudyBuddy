"""저장된 선생님 자료의 벡터를 새 임베딩 모델로 다시 만든다 (모델을 바꾼 뒤 한 번 실행).

- 청크 글자는 Chroma 에 이미 들어 있으므로 원본 PDF 가 없어도 된다. 글자·쪽수·메타데이터는 그대로, 벡터만 새로 만든다.
- 순서: ① data/chroma 를 통째로 백업 폴더에 복사 → ② 선생님(컬렉션)마다 새 컬렉션에 새 벡터로 저장 → ③ 개수가 맞으면 옛 컬렉션을 지우고 이름을 바꿔 교체.
  중간에 실패하면 옛 컬렉션은 그대로 남아 있고, 백업 폴더로도 되돌릴 수 있다.
- 이미 같은 모델로 만든 컬렉션(메타데이터 `embedding_model` 이 같음)은 건너뛴다.
- 실행 전에 Streamlit 앱을 꺼 둘 것(앱이 같은 폴더를 열고 있으면 안 된다).

사용(프로젝트 폴더에서):  python -m studybuddy.reembed            # .env 의 EMBEDDING_MODEL(없으면 기본 모델) 로
                           python -m studybuddy.reembed --no-backup
"""
from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path

from .config import load_settings
from .teachers import PREFIX

BATCH = 64  # 한 번에 Chroma 에 넣을 청크 수


def reembed(chroma_dir: Path, embedder, model_name: str, backup: bool = True, log=print) -> dict[str, int]:
    """선생님별로 다시 저장한 청크 수를 반환 {컬렉션 이름: 청크 수}. 건너뛴 컬렉션은 포함하지 않는다."""
    import chromadb

    chroma_dir = Path(chroma_dir)
    if backup:
        dest = chroma_dir.parent / f"{chroma_dir.name}_backup_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.copytree(chroma_dir, dest)
        log(f"백업: {dest}")

    client = chromadb.PersistentClient(path=str(chroma_dir))
    done: dict[str, int] = {}
    for info in client.list_collections():
        name = info.name
        if not name.startswith(PREFIX):
            continue
        old = client.get_collection(name, embedding_function=None)
        meta = dict(old.metadata or {})
        if meta.get("embedding_model") == model_name:
            log(f"건너뜀(이미 {model_name}): {meta.get('teacher_name', name)}")
            continue
        got = old.get(include=["documents", "metadatas"])
        ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
        label = meta.get("teacher_name", name)
        log(f"{label}: 청크 {len(ids)}개 다시 저장 중…")

        tmp_name = name + "-new"
        try:
            client.delete_collection(tmp_name)  # 이전 실행이 중간에 멈춘 흔적이 있으면 정리
        except Exception:
            pass
        new_meta = {**meta, "embedding_model": model_name}
        new = client.create_collection(tmp_name, metadata=new_meta, embedding_function=None)
        t0 = time.time()
        for i in range(0, len(ids), BATCH):
            part = slice(i, i + BATCH)
            new.add(
                ids=ids[part],
                documents=docs[part],
                embeddings=embedder.embed_passages(docs[part]),
                metadatas=metas[part],
            )
        if new.count() != len(ids):
            client.delete_collection(tmp_name)
            raise RuntimeError(f"{label}: 저장된 개수가 다릅니다({new.count()} ≠ {len(ids)}). 옛 자료는 그대로 두었습니다.")
        client.delete_collection(name)
        new.modify(name=name)
        done[name] = len(ids)
        log(f"  완료 ({time.time() - t0:.1f}초)")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="저장된 자료의 벡터를 현재 임베딩 모델로 다시 만든다")
    ap.add_argument("--no-backup", action="store_true", help="백업 폴더를 만들지 않는다")
    args = ap.parse_args()

    from .embedder import Embedder

    s = load_settings()
    if not s.chroma_dir.exists():
        print("저장된 자료가 없습니다.")
        return
    print(f"모델: {s.embedding_model}  /  폴더: {s.chroma_dir}")
    done = reembed(s.chroma_dir, Embedder(s.embedding_model), s.embedding_model, backup=not args.no_backup)
    print(f"끝: 선생님 {len(done)}명, 청크 {sum(done.values())}개를 다시 저장했습니다." if done else "다시 저장할 자료가 없습니다.")


if __name__ == "__main__":
    main()
