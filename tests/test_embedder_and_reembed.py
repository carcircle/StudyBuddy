"""임베딩 모델별 입력 형식, fp16 NaN 대비, 모델 교체 후 재저장 테스트. 진짜 모델은 내려받지 않는다."""
import numpy as np
import pytest

from studybuddy.embedder import QWEN3_BATCH_SIZE, Embedder
from studybuddy.knowledge_base import KnowledgeBase
from studybuddy.reembed import reembed
from studybuddy.teachers import TeacherStore
from test_knowledge_base import FakeEmbedder, chunk


class FakeST:
    """SentenceTransformer 흉내: 받은 입력과 prompt_name 을 기록한다."""

    def __init__(self, prompts=None, nan_first=False):
        self.prompts = prompts or {}
        self.nan_first = nan_first
        self.calls = []

    def encode(self, texts, prompt_name=None, **kw):
        self.calls.append((list(texts), prompt_name))
        out = np.ones((len(texts), 3), dtype="float32")
        if self.nan_first and len(self.calls) == 1:
            out[0, 0] = np.nan
        return out


def embedder_with(model_name, fake):
    e = Embedder(model_name)
    e._build = lambda use_half: fake
    e._gpu_available = lambda: True
    return e


def test_e5_uses_manual_prefixes_and_no_prompt_name():
    fake = FakeST(prompts={"query": "x"})
    e = embedder_with("intfloat/multilingual-e5-small", fake)
    e.embed_passages(["청크"])
    e.embed_query("질문")
    assert fake.calls[0] == (["passage: 청크"], None)
    assert fake.calls[1] == (["query: 질문"], None)


def test_other_models_use_model_query_prompt_for_queries_only():
    fake = FakeST(prompts={"query": "Instruct: ..."})
    e = embedder_with("Qwen/Qwen3-Embedding-4B", fake)
    e.embed_passages(["청크"])
    e.embed_query("질문")
    assert fake.calls[0] == (["청크"], None)  # 청크는 그대로
    assert fake.calls[1] == (["질문"], "query")  # 질문만 질문용 프롬프트


def test_model_without_query_prompt_is_plain():
    fake = FakeST(prompts={})
    e = embedder_with("some/other-model", fake)
    e.embed_query("질문")
    assert fake.calls[0] == (["질문"], None)


def test_qwen3_defaults_to_small_batch():
    assert Embedder("Qwen/Qwen3-Embedding-4B").batch_size == QWEN3_BATCH_SIZE
    assert Embedder("intfloat/multilingual-e5-small").batch_size == 32
    assert Embedder("Qwen/Qwen3-Embedding-4B", batch_size=2).batch_size == 2


def test_fp16_nan_falls_back_to_float32():
    built = []
    first, second = FakeST(prompts={"query": "q"}, nan_first=True), FakeST(prompts={"query": "q"})

    e = Embedder("Qwen/Qwen3-Embedding-4B")
    e._gpu_available = lambda: True

    def build(use_half):
        built.append(use_half)
        return first if len(built) == 1 else second

    e._build = build
    vec = e.embed_query("질문")
    assert built == [True, False]  # fp16 → 계산이 깨져 fp32 로 다시 올림
    assert np.isfinite(vec).all()


def test_qwen3_stays_float32_without_gpu():
    built = []
    e = Embedder("Qwen/Qwen3-Embedding-4B")
    e._gpu_available = lambda: False
    e._build = lambda use_half: (built.append(use_half), FakeST())[1]
    e.embed_query("질문")
    assert built == [False]


class OtherDimEmbedder(FakeEmbedder):
    """차원이 다른 새 모델 흉내(모델 교체 후 벡터 차원이 바뀌는 상황)."""

    DIM = 32


def test_reembed_replaces_vectors_and_keeps_text_and_names(tmp_path):
    chroma = tmp_path / "chroma"
    store = TeacherStore(chroma, FakeEmbedder())
    t = store.create("SQLD 선생님")
    kb = store.open(t.id)
    kb.add_document([chunk("a.pdf", 0, "정규화는 이상현상을 줄인다", 1), chunk("a.pdf", 1, "트랜잭션은 ACID", 2, 3)])
    del store, kb

    done = reembed(chroma, OtherDimEmbedder(), "new-model", backup=True, log=lambda *_: None)
    assert done == {t.id: 2}
    assert len(list(tmp_path.glob("chroma_backup_*"))) == 1

    store = TeacherStore(chroma, OtherDimEmbedder())
    assert [x.name for x in store.list()] == ["SQLD 선생님"]  # 한글 이름(메타데이터) 유지
    kb = store.open(t.id)
    assert kb.count() == 2
    hits = kb.search("트랜잭션 ACID", top_k=1)  # 새 차원으로 질문해도 검색됨
    assert hits[0].text == "트랜잭션은 ACID" and hits[0].pages == "p.2-3"

    # 같은 모델로 다시 실행하면 건너뜀
    assert reembed(chroma, OtherDimEmbedder(), "new-model", backup=False, log=lambda *_: None) == {}


def test_reembed_leaves_old_collection_if_count_mismatch(tmp_path, monkeypatch):
    chroma = tmp_path / "chroma"
    store = TeacherStore(chroma, FakeEmbedder())
    t = store.create("A")
    store.open(t.id).add_document([chunk("a.pdf", 0, "내용", 1)])
    del store

    class BadEmbedder(OtherDimEmbedder):
        def embed_passages(self, texts):
            raise RuntimeError("임베딩 실패")

    with pytest.raises(RuntimeError):
        reembed(chroma, BadEmbedder(), "new-model", backup=False, log=lambda *_: None)
    kb = TeacherStore(chroma, FakeEmbedder()).open(t.id)
    assert kb.count() == 1  # 옛 자료는 그대로
