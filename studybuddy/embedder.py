"""임베딩 (4번 설계 → 5번 구현).

임베딩 = 문장을 '의미가 비슷하면 가까워지는 숫자 벡터'로 바꾸는 것.
질문과 청크를 **같은 모델**로 바꿔야 거리를 비교할 수 있다. 그래서 질문할 때도 모델이 메모리에 올라와 있어야 한다.

- 모델은 로컬에서 실행한다(sentence-transformers). 처음 쓸 때 한 번 내려받고 그 뒤는 인터넷이 필요 없다.
- 모델 로딩은 느리므로 처음 임베딩이 필요할 때까지 미룬다(lazy). 그래서 import 만으로는 무겁지 않다.
  앱에서는 `st.cache_resource` 로 한 번만 만들어 계속 쓴다(질문마다 다시 로딩하지 않음).
- 모델마다 '질문용 입력 형식'이 다르다(2026-11-12 비교 실험에서 확인, docs/09):
  - e5 계열: 입력 앞에 `query: ` / `passage: ` 접두어를 직접 붙인다.
  - 그 밖의 모델(Qwen3-Embedding 등): 모델 설정에 들어 있는 질문용 프롬프트(`query`)로 질문만 변환한다. 청크는 그대로.
  - Qwen3-Embedding 은 마지막 토큰을 쓰는 모델이라 왼쪽 패딩이 필요하고, GPU(MPS/CUDA)에서는 fp16 으로 올려 메모리를 절반으로 줄인다.
    fp16 계산이 깨지면(NaN) fp32 로 다시 올려 계산한다.
"""
from __future__ import annotations

from collections.abc import Sequence

DEFAULT_BATCH_SIZE = 32
QWEN3_BATCH_SIZE = 4  # 4B 모델이라 한 번에 많이 넣으면 메모리가 급증한다(비교 실험에서 4로 검증)


class Embedder:
    def __init__(self, model_name: str, batch_size: int | None = None):
        self.model_name = model_name
        name = model_name.lower()
        self._is_e5 = "e5" in name
        self._is_qwen3 = "qwen3-embedding" in name
        self.batch_size = batch_size or (QWEN3_BATCH_SIZE if self._is_qwen3 else DEFAULT_BATCH_SIZE)
        self._query_prefix = "query: " if self._is_e5 else ""
        self._passage_prefix = "passage: " if self._is_e5 else ""
        self._query_prompt: str | None = None  # 로딩 후 모델에 'query' 프롬프트가 있으면 "query"
        self._model = None

    # ------------------------------------------------------------ 로딩
    def _build(self, use_half: bool):
        # 무거운 import 는 실제로 필요할 때만 (앱 시작/테스트 속도)
        from sentence_transformers import SentenceTransformer

        kwargs: dict = {}
        if use_half:
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        if self._is_qwen3:  # 마지막 토큰을 쓰는 모델이라 왼쪽 패딩이 필요
            try:
                return SentenceTransformer(self.model_name, processor_kwargs={"padding_side": "left"}, **kwargs)
            except TypeError:  # 구버전 sentence-transformers
                return SentenceTransformer(self.model_name, tokenizer_kwargs={"padding_side": "left"}, **kwargs)
        return SentenceTransformer(self.model_name, **kwargs)

    @staticmethod
    def _gpu_available() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available() or torch.backends.mps.is_available())
        except Exception:
            return False

    def _load(self, force_float32: bool = False):
        if self._model is None or force_float32:
            use_half = self._is_qwen3 and not force_float32 and self._gpu_available()
            self._model = self._build(use_half)
            prompts = getattr(self._model, "prompts", None) or {}
            self._query_prompt = "query" if (not self._is_e5 and "query" in prompts) else None
        return self._model

    # ------------------------------------------------------------ 변환
    def _encode(self, texts: Sequence[str], query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        for attempt in range(2):
            model = self._load(force_float32=(attempt == 1))
            kwargs = {"prompt_name": self._query_prompt} if (query and self._query_prompt) else {}
            vectors = model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,  # 길이를 1로 맞춰 cosine 거리가 안정적으로 나오게 함
                show_progress_bar=False,
                **kwargs,
            )
            if _all_finite(vectors) or attempt == 1:
                return [v.tolist() for v in vectors]
        return []  # 도달하지 않음

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """저장할 청크 텍스트들을 벡터로."""
        return self._encode([self._passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        """사용자 질문 하나를 벡터로."""
        return self._encode([self._query_prefix + text], query=True)[0]


def _all_finite(vectors) -> bool:
    try:
        import numpy as np

        return bool(np.isfinite(np.asarray(vectors, dtype="float32")).all())
    except Exception:
        return True
