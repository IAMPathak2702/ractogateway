"""Offline tests for the multilingual / local embedding backends.

No network access and no model downloads: every SDK (sentence-transformers,
transformers, torch, fastembed, ollama, huggingface_hub, cohere, httpx,
voyageai, boto3) is replaced with a small fake injected into ``sys.modules``
or passed in directly.
"""

from __future__ import annotations

import json
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import pytest

np = pytest.importorskip("numpy")

from ractogateway.rag.embedders import (
    MULTILINGUAL_EMBEDDERS,
    BaseEmbedder,
    BedrockEmbedder,
    CohereEmbedder,
    FastEmbedEmbedder,
    GoogleEmbedder,
    HuggingFaceInferenceEmbedder,
    HuggingFaceLocalEmbedder,
    JinaEmbedder,
    MistralEmbedder,
    OllamaEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
    _utils,
    download_embedding_model,
    get_multilingual_embedder,
    list_multilingual_embedders,
)
from ractogateway.rag.embedders.hf_local_embedder import default_pooling

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _install(monkeypatch: pytest.MonkeyPatch, name: str, module: Any) -> None:
    monkeypatch.setitem(sys.modules, name, module)


def _block(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make ``import name`` raise ImportError."""
    monkeypatch.setitem(sys.modules, name, None)


def _text_vec(text: str, dim: int = 4) -> list[float]:
    """Deterministic non-normalised vector derived from a text."""
    base = float(len(text))
    return [base + i for i in range(dim)]


def _fake_torch(*, cuda: bool = False, mps: bool = False) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.float16 = np.float16  # type: ignore[attr-defined]
    torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch.float32 = np.float32  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)  # type: ignore[attr-defined]
    torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: mps)
    )

    @contextmanager
    def inference_mode() -> Any:
        yield

    torch.inference_mode = inference_mode  # type: ignore[attr-defined]
    torch.arange = lambda n, device=None: FakeTensor(np.arange(n))  # type: ignore[attr-defined]
    return torch


class FakeTensor:
    """Tiny numpy-backed stand-in for ``torch.Tensor`` (only ops we use)."""

    device = "cpu"

    def __init__(self, a: Any) -> None:
        self.a = np.asarray(a)

    @staticmethod
    def _u(x: Any) -> Any:
        if isinstance(x, FakeTensor):
            return x.a
        if isinstance(x, tuple):
            return tuple(FakeTensor._u(i) for i in x)
        return x

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.a.shape)

    @property
    def dtype(self) -> Any:
        return self.a.dtype

    def __getitem__(self, idx: Any) -> FakeTensor:
        return FakeTensor(self.a[self._u(idx)])

    def __int__(self) -> int:
        return int(self.a)

    def __sub__(self, o: Any) -> FakeTensor:
        return FakeTensor(self.a - self._u(o))

    def __mul__(self, o: Any) -> FakeTensor:
        return FakeTensor(self.a * self._u(o))

    def __truediv__(self, o: Any) -> FakeTensor:
        return FakeTensor(self.a / self._u(o))

    def sum(self, dim: int | None = None, keepdim: bool = False) -> FakeTensor:
        return FakeTensor(self.a.sum(axis=dim, keepdims=keepdim))

    def unsqueeze(self, d: int) -> FakeTensor:
        return FakeTensor(np.expand_dims(self.a, d))

    def to(self, *args: Any, **kw: Any) -> FakeTensor:
        for x in args:
            if isinstance(x, np.dtype) or (isinstance(x, type) and issubclass(x, np.generic)):
                return FakeTensor(self.a.astype(x))
        return self

    def clamp(self, min: float) -> FakeTensor:
        return FakeTensor(np.maximum(self.a, min))

    def float(self) -> FakeTensor:
        return FakeTensor(self.a.astype(np.float32))

    def cpu(self) -> FakeTensor:
        return self

    def tolist(self) -> Any:
        return self.a.tolist()


# ---------------------------------------------------------------------------
# _utils
# ---------------------------------------------------------------------------


class TestUtils:
    def test_l2_normalize(self) -> None:
        assert _utils.l2_normalize([3.0, 4.0]) == [0.6, 0.8]
        assert _utils.l2_normalize([0.0, 0.0]) == [0.0, 0.0]

    def test_postprocess_truncates_then_normalises(self) -> None:
        out = _utils.postprocess([[3.0, 4.0, 100.0]], dimensions=2, normalize=True)
        assert out == [[0.6, 0.8]]
        raw = _utils.postprocess([[3.0, 4.0, 100.0]], dimensions=None, normalize=False)
        assert raw == [[3.0, 4.0, 100.0]]

    def test_mean_pool(self) -> None:
        assert _utils.mean_pool([[1.0, 2.0], [3.0, 4.0]]) == [2.0, 3.0]
        assert _utils.mean_pool([]) == []

    def test_batched(self) -> None:
        assert list(_utils.batched(["a", "b", "c"], 2)) == [["a", "b"], ["c"]]
        with pytest.raises(ValueError):
            list(_utils.batched(["a"], 0))

    @pytest.mark.parametrize(
        ("model", "q", "d"),
        [
            ("intfloat/multilingual-e5-small", "query: ", "passage: "),
            ("intfloat/e5-large-v2", "query: ", "passage: "),
            (r"C:\models\multilingual-e5-base", "query: ", "passage: "),
            ("/opt/models/multilingual-e5-base/", "query: ", "passage: "),
            ("BAAI/bge-m3", "", ""),
            ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
        ],
    )
    def test_resolve_prefixes(self, model: str, q: str, d: str) -> None:
        assert _utils.resolve_prefixes(model, None, None) == (q, d)

    def test_instruct_prefix_for_qwen3(self) -> None:
        q, d = _utils.resolve_prefixes("Qwen/Qwen3-Embedding-0.6B", None, None)
        assert q.startswith("Instruct: ") and q.endswith("\nQuery: ")
        assert d == ""

    def test_explicit_prefix_overrides(self) -> None:
        assert _utils.resolve_prefixes("intfloat/multilingual-e5-small", "Q:", "") == ("Q:", "")

    def test_resolve_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _utils.resolve_device("cpu") == "cpu"
        assert _utils.resolve_device(None) is None
        _install(monkeypatch, "torch", _fake_torch(cuda=True))
        assert _utils.resolve_device("auto") == "cuda"
        _install(monkeypatch, "torch", _fake_torch(mps=True))
        assert _utils.resolve_device("auto") == "mps"
        _install(monkeypatch, "torch", _fake_torch())
        assert _utils.resolve_device("auto") == "cpu"
        _block(monkeypatch, "torch")
        assert _utils.resolve_device("auto") is None


# ---------------------------------------------------------------------------
# BaseEmbedder defaults (backward compatible embed_query)
# ---------------------------------------------------------------------------


class _Plain(BaseEmbedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_text_vec(t) for t in texts]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


class TestBaseDefaults:
    def test_embed_query_default(self) -> None:
        assert _Plain().embed_query("abc") == _text_vec("abc")

    async def test_aembed_query_default(self) -> None:
        assert await _Plain().aembed_query("abc") == _text_vec("abc")

    def test_rag_pipeline_uses_embed_query(self) -> None:
        from ractogateway.rag import InMemoryVectorStore, RactoRAG

        class Spy(_Plain):
            def __init__(self) -> None:
                self.queries: list[str] = []

            def embed_query(self, text: str) -> list[float]:
                self.queries.append(text)
                return super().embed_query(text)

        spy = Spy()
        rag = RactoRAG(vector_store=InMemoryVectorStore(), embedder=spy)
        assert rag.retrieve("hello") == []
        assert spy.queries == ["hello"]


# ---------------------------------------------------------------------------
# SentenceTransformerEmbedder
# ---------------------------------------------------------------------------


class _FakeST:
    instances: ClassVar[list[_FakeST]] = []

    def __init__(self, name: str, **kw: Any) -> None:
        self.name = name
        self.kw = kw
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.half_called = False
        self.max_seq_length = 512
        _FakeST.instances.append(self)

    def encode(self, inputs: list[str], **kw: Any) -> Any:
        self.calls.append((list(inputs), kw))
        return np.array([_text_vec(t) for t in inputs], dtype=np.float32)

    def half(self) -> _FakeST:
        self.half_called = True
        return self

    def to(self, dtype: Any) -> _FakeST:
        self.to_dtype = dtype
        return self

    def get_sentence_embedding_dimension(self) -> int:
        return 4


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> type[_FakeST]:
    _FakeST.instances = []
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]
    _install(monkeypatch, "sentence_transformers", mod)
    _install(monkeypatch, "torch", _fake_torch())
    return _FakeST


class TestSentenceTransformer:
    def test_e5_prefixes_and_normalisation(self, fake_st: type[_FakeST]) -> None:
        emb = SentenceTransformerEmbedder()
        docs = emb.embed(["hola", "bonjour"])
        q = emb.embed_query("hallo")
        model = fake_st.instances[0]
        assert model.calls[0][0] == ["passage: hola", "passage: bonjour"]
        assert model.calls[1][0] == ["query: hallo"]
        assert model.calls[0][1]["normalize_embeddings"] is False
        assert all(abs(_norm(v) - 1.0) < 1e-6 for v in [*docs, q])
        assert len(fake_st.instances) == 1  # loaded once

    def test_bge_no_prefix_no_normalise_dims(self, fake_st: type[_FakeST]) -> None:
        emb = SentenceTransformerEmbedder("BAAI/bge-m3", normalize=False, dimensions=2)
        out = emb.embed(["abc"])
        assert fake_st.instances[0].calls[0][0] == ["abc"]
        assert out == [[3.0, 4.0]]
        assert emb.dimension == 2

    def test_load_options_forwarded(self, fake_st: type[_FakeST]) -> None:
        emb = SentenceTransformerEmbedder(
            "/models/gte",
            device="cpu",
            cache_folder="/cache",
            revision="abc123",
            local_files_only=True,
            trust_remote_code=True,
            max_length=256,
            batch_size=7,
        )
        emb.embed(["x"])
        m = fake_st.instances[0]
        assert m.name == "/models/gte"
        assert m.kw == {
            "device": "cpu",
            "cache_folder": "/cache",
            "revision": "abc123",
            "local_files_only": True,
            "trust_remote_code": True,
        }
        assert m.max_seq_length == 256
        assert m.calls[0][1]["batch_size"] == 7
        assert emb.dimension == 4

    def test_device_auto_cuda_uses_fp16(
        self, fake_st: type[_FakeST], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(monkeypatch, "torch", _fake_torch(cuda=True))
        SentenceTransformerEmbedder().embed(["x"])
        m = fake_st.instances[0]
        assert m.kw["device"] == "cuda"
        assert m.half_called

    def test_bf16(self, fake_st: type[_FakeST]) -> None:
        SentenceTransformerEmbedder(device="cpu", precision="bf16").embed(["x"])
        assert fake_st.instances[0].to_dtype == "bfloat16"

    def test_query_instruction(self, fake_st: type[_FakeST]) -> None:
        emb = SentenceTransformerEmbedder("BAAI/bge-m3", query_instruction="Find docs")
        emb.embed_query("q")
        assert fake_st.instances[0].calls[0][0] == ["Instruct: Find docs\nQuery: q"]

    def test_empty_input(self, fake_st: type[_FakeST]) -> None:
        assert SentenceTransformerEmbedder().embed([]) == []
        assert fake_st.instances == []

    async def test_async(self, fake_st: type[_FakeST]) -> None:
        emb = SentenceTransformerEmbedder()
        docs = await emb.aembed(["a", "b"])
        q = await emb.aembed_query("c")
        assert len(docs) == 2 and len(q) == 4

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "sentence_transformers")
        with pytest.raises(ImportError, match=r"pip install ractogateway\[rag-local-embed\]"):
            SentenceTransformerEmbedder().embed(["x"])


# ---------------------------------------------------------------------------
# HuggingFaceLocalEmbedder (plain transformers)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self) -> None:
        self.padding_side = "right"
        self.calls: list[list[str]] = []

    def __call__(self, batch: list[str], **kw: Any) -> dict[str, FakeTensor]:
        self.calls.append(list(batch))
        self.kw = kw
        toks = [t.split()[: kw["max_length"]] for t in batch]
        width = max(len(t) for t in toks)
        ids = np.zeros((len(batch), width, 1))
        mask = np.zeros((len(batch), width), dtype=np.int64)
        for b, words in enumerate(toks):
            pad = width - len(words)
            for j, w in enumerate(words):
                pos = j + pad if self.padding_side == "left" else j
                ids[b, pos, 0] = len(w)
                mask[b, pos] = 1
        return {"input_ids": FakeTensor(ids), "attention_mask": FakeTensor(mask)}


class _FakeHFModel:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(hidden_size=3)
        self.to_kw: dict[str, Any] = {}
        self.evaluated = False
        self.forward_calls = 0

    def to(self, **kw: Any) -> _FakeHFModel:
        self.to_kw = kw
        return self

    def eval(self) -> None:
        self.evaluated = True

    def __call__(self, input_ids: FakeTensor, attention_mask: FakeTensor) -> Any:
        self.forward_calls += 1
        lens = input_ids.a[..., 0]
        positions = np.arange(lens.shape[1])[None, :].repeat(lens.shape[0], 0)
        # hidden[b, t] = [word_len, position, 1.0]
        hidden = np.stack([lens, positions, np.ones_like(lens)], axis=-1)
        return types.SimpleNamespace(last_hidden_state=FakeTensor(hidden))


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(tokenizer=_FakeTokenizer(), model=_FakeHFModel(), kw={})

    def tok_from_pretrained(name: str, **kw: Any) -> _FakeTokenizer:
        state.name = name
        state.kw = kw
        return state.tokenizer

    def model_from_pretrained(name: str, **kw: Any) -> _FakeHFModel:
        state.model_kw = kw
        return state.model

    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=tok_from_pretrained)  # type: ignore[attr-defined]
    mod.AutoModel = types.SimpleNamespace(from_pretrained=model_from_pretrained)  # type: ignore[attr-defined]
    _install(monkeypatch, "transformers", mod)
    _install(monkeypatch, "torch", _fake_torch())
    return state


class TestHuggingFaceLocal:
    def test_default_pooling_heuristic(self) -> None:
        assert default_pooling("intfloat/multilingual-e5-small") == "mean"
        assert default_pooling("BAAI/bge-m3") == "cls"
        assert default_pooling("Qwen/Qwen3-Embedding-0.6B") == "last_token"
        assert default_pooling("intfloat/e5-mistral-7b-instruct") == "last_token"
        assert default_pooling("Alibaba-NLP/gte-multilingual-base") == "cls"

    def test_mean_pooling_ignores_padding(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder("my/model", pooling="mean", normalize=False)
        out = emb.embed(["aa bbbb", "c"])
        # doc 1: word lens 2,4 ; positions 0,1 -> mean [3, 0.5, 1]
        # doc 2: word len 1 (padding excluded) -> [1, 0, 1]
        assert out == [[3.0, 0.5, 1.0], [1.0, 0.0, 1.0]]
        assert fake_hf.model.evaluated
        assert fake_hf.model.to_kw == {"device": "cpu", "dtype": np.float32}

    def test_cls_pooling(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder("BAAI/bge-m3", normalize=False)
        assert emb.pooling == "cls"
        assert emb.embed(["aaa bb"]) == [[3.0, 0.0, 1.0]]

    def test_last_token_pooling_left_padding(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder("Qwen/Qwen3-Embedding-0.6B", normalize=False)
        out = emb.embed(["aa bbbb", "c"])
        assert fake_hf.tokenizer.padding_side == "left"
        # last real token of doc1 = "bbbb" at pos 1; doc2 left padded "c" at pos 1
        assert out == [[4.0, 1.0, 1.0], [1.0, 1.0, 1.0]]

    def test_last_token_pooling_right_padding(self) -> None:
        from ractogateway.rag.embedders.hf_local_embedder import pool_hidden_states

        torch = _fake_torch()
        hidden = FakeTensor(np.arange(2 * 3 * 2).reshape(2, 3, 2).astype(float))
        mask = FakeTensor(np.array([[1, 1, 1], [1, 0, 0]]))
        out = pool_hidden_states(hidden, mask, "last_token", torch).tolist()
        assert out == [[4.0, 5.0], [6.0, 7.0]]

    def test_qwen3_query_instruction_and_batching(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder(
            "Qwen/Qwen3-Embedding-0.6B", batch_size=2, query_instruction="Find it"
        )
        emb.embed(["a", "b", "c", "d", "e"])
        assert fake_hf.model.forward_calls == 3
        emb.embed_query("hello")
        assert fake_hf.tokenizer.calls[-1] == ["Instruct: Find it\nQuery: hello"]
        assert fake_hf.tokenizer.calls[0] == ["a", "b"]  # no document prefix

    def test_e5_prefix_normalise_dims(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder(dimensions=2)
        v = emb.embed_query("xyz")
        assert fake_hf.tokenizer.calls[0] == ["query: xyz"]
        assert len(v) == 2 and abs(_norm(v) - 1.0) < 1e-6
        emb.embed(["doc"])
        assert fake_hf.tokenizer.calls[1] == ["passage: doc"]

    def test_pretrained_kwargs_and_fp16_on_cuda(
        self, fake_hf: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(monkeypatch, "torch", _fake_torch(cuda=True))
        emb = HuggingFaceLocalEmbedder(
            "/local/dir",
            cache_dir="/c",
            revision="v1",
            local_files_only=True,
            trust_remote_code=True,
            max_length=64,
        )
        emb.embed(["a"])
        expected = {
            "cache_dir": "/c",
            "revision": "v1",
            "local_files_only": True,
            "trust_remote_code": True,
        }
        assert fake_hf.name == "/local/dir"
        assert fake_hf.kw == expected
        assert fake_hf.model_kw == expected
        assert fake_hf.model.to_kw == {"device": "cuda", "dtype": np.float16}
        assert fake_hf.tokenizer.kw["max_length"] == 64
        assert emb.dimension == 3

    async def test_async(self, fake_hf: types.SimpleNamespace) -> None:
        emb = HuggingFaceLocalEmbedder()
        assert len(await emb.aembed(["a", "b"])) == 2
        assert len(await emb.aembed_query("a")) == 3

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "transformers")
        with pytest.raises(ImportError, match=r"pip install ractogateway\[rag-hf-embed\]"):
            HuggingFaceLocalEmbedder().embed(["x"])

    def test_bad_batch_size(self) -> None:
        with pytest.raises(ValueError):
            HuggingFaceLocalEmbedder(batch_size=0)


# ---------------------------------------------------------------------------
# download_embedding_model
# ---------------------------------------------------------------------------


class TestDownload:
    def _hub(self, monkeypatch: pytest.MonkeyPatch, files: list[str]) -> dict[str, Any]:
        calls: dict[str, Any] = {}
        mod = types.ModuleType("huggingface_hub")

        def snapshot_download(**kw: Any) -> str:
            calls.update(kw)
            return "/cache/models--x/snapshots/abc"

        mod.snapshot_download = snapshot_download  # type: ignore[attr-defined]
        mod.list_repo_files = lambda *a, **k: files  # type: ignore[attr-defined]
        _install(monkeypatch, "huggingface_hub", mod)
        return calls

    def test_download_safetensors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        calls = self._hub(monkeypatch, ["model.safetensors", "config.json"])
        path = download_embedding_model("BAAI/bge-m3", cache_dir="/cache", revision="main")
        assert path == Path("/cache/models--x/snapshots/abc")
        assert calls["repo_id"] == "BAAI/bge-m3"
        assert calls["cache_dir"] == "/cache"
        assert calls["revision"] == "main"
        assert "*.safetensors" in calls["allow_patterns"]
        assert "*.bin" not in calls["allow_patterns"]
        assert "token" not in calls

    def test_download_bin_fallback_and_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        calls = self._hub(monkeypatch, ["pytorch_model.bin"])
        download_embedding_model("old/model", local_dir="/out")
        assert "*.bin" in calls["allow_patterns"]
        assert calls["local_dir"] == "/out"
        assert calls["token"] == "hf_x"  # noqa: S105

    def test_download_custom_patterns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._hub(monkeypatch, [])
        download_embedding_model("m", allow_patterns=["*"])
        assert calls["allow_patterns"] == ["*"]

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "huggingface_hub")
        with pytest.raises(ImportError, match=r"ractogateway\[huggingface\]"):
            download_embedding_model("m")


# ---------------------------------------------------------------------------
# FastEmbedEmbedder
# ---------------------------------------------------------------------------


class TestFastEmbed:
    def _install(self, monkeypatch: pytest.MonkeyPatch, *, with_qp: bool) -> list[Any]:
        log: list[Any] = []

        class TextEmbedding:
            def __init__(self, model_name: str, **kw: Any) -> None:
                log.append(("init", model_name, kw))

            def embed(self, docs: list[str], batch_size: int = 256) -> Any:
                log.append(("embed", list(docs), batch_size))
                return (np.array(_text_vec(d)) for d in docs)

        if with_qp:

            def passage_embed(self: Any, docs: list[str], batch_size: int = 256) -> Any:
                log.append(("passage", list(docs), batch_size))
                return (np.array(_text_vec(d)) for d in docs)

            def query_embed(self: Any, q: list[str]) -> Any:
                log.append(("query", list(q)))
                return (np.array(_text_vec(d)) for d in q)

            TextEmbedding.passage_embed = passage_embed  # type: ignore[attr-defined]
            TextEmbedding.query_embed = query_embed  # type: ignore[attr-defined]

        mod = types.ModuleType("fastembed")
        mod.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
        _install(monkeypatch, "fastembed", mod)
        return log

    def test_query_and_passage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        log = self._install(monkeypatch, with_qp=True)
        emb = FastEmbedEmbedder(batch_size=8, threads=2, cache_dir="/c")
        docs = emb.embed(["uno", "dos"])
        q = emb.embed_query("tres")
        assert log[0] == (
            "init",
            "intfloat/multilingual-e5-large",
            {"cache_dir": "/c", "threads": 2},
        )
        assert log[1] == ("passage", ["passage: uno", "passage: dos"], 8)
        assert log[2] == ("query", ["query: tres"])
        assert all(abs(_norm(v) - 1.0) < 1e-6 for v in [*docs, q])
        assert emb.dimension == 1024

    def test_fallback_to_embed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        log = self._install(monkeypatch, with_qp=False)
        emb = FastEmbedEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        emb.embed(["a"])
        emb.embed_query("b")
        assert log[1][0] == "embed" and log[1][1] == ["a"]
        assert log[2][0] == "embed" and log[2][1] == ["b"]

    async def test_async_dims(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._install(monkeypatch, with_qp=True)
        emb = FastEmbedEmbedder(dimensions=2, normalize=False, query_prefix="", document_prefix="")
        assert await emb.aembed(["ab"]) == [[2.0, 3.0]]
        assert await emb.aembed_query("ab") == [2.0, 3.0]

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "fastembed")
        with pytest.raises(ImportError, match=r"ractogateway\[rag-fastembed\]"):
            FastEmbedEmbedder().embed(["x"])


# ---------------------------------------------------------------------------
# OllamaEmbedder
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    log: list[Any] = []

    class Client:
        def __init__(self, **kw: Any) -> None:
            log.append(("client", kw))

        def embed(self, **kw: Any) -> Any:
            log.append(("embed", kw))
            return types.SimpleNamespace(embeddings=[_text_vec(t) for t in kw["input"]])

    class AsyncClient(Client):
        async def embed(self, **kw: Any) -> Any:  # type: ignore[override]
            log.append(("aembed", kw))
            return {"embeddings": [_text_vec(t) for t in kw["input"]]}

    mod = types.ModuleType("ollama")
    mod.Client = Client  # type: ignore[attr-defined]
    mod.AsyncClient = AsyncClient  # type: ignore[attr-defined]
    _install(monkeypatch, "ollama", mod)
    return log


class TestOllama:
    def test_batching_and_host(
        self, fake_ollama: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OLLAMA_HOST", "http://gpu:11434")
        emb = OllamaEmbedder(batch_size=2, keep_alive="5m")
        out = emb.embed(["a", "b", "c"])
        assert len(out) == 3
        assert fake_ollama[0] == ("client", {"host": "http://gpu:11434", "timeout": 120.0})
        embeds = [e for e in fake_ollama if e[0] == "embed"]
        assert [e[1]["input"] for e in embeds] == [["a", "b"], ["c"]]
        assert embeds[0][1]["model"] == "bge-m3"
        assert embeds[0][1]["keep_alive"] == "5m"
        assert emb.dimension == 1024

    def test_e5_prefix(self, fake_ollama: list[Any]) -> None:
        emb = OllamaEmbedder("jeffh/intfloat-multilingual-e5-large:f16", normalize=False)
        emb.embed_query("q")
        assert fake_ollama[-1][1]["input"] == ["q"]  # tag basename is not "e5-*"
        emb2 = OllamaEmbedder("multilingual-e5-large", dimensions=2, normalize=False)
        v = emb2.embed_query("ab")
        assert fake_ollama[-1][1]["input"] == ["query: ab"]
        assert v == [9.0, 10.0]

    async def test_async(self, fake_ollama: list[Any]) -> None:
        emb = OllamaEmbedder()
        out = await emb.aembed(["x", "y"])
        q = await emb.aembed_query("z")
        assert len(out) == 2 and abs(_norm(q) - 1.0) < 1e-6
        assert fake_ollama[-1][0] == "aembed"

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "ollama")
        with pytest.raises(ImportError, match=r"ractogateway\[ollama\]"):
            OllamaEmbedder().embed(["x"])


# ---------------------------------------------------------------------------
# HuggingFaceInferenceEmbedder
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(mode="sentence", clients=[], calls=[])

    def _result(payload: Any) -> Any:
        texts = [payload] if isinstance(payload, str) else payload
        if state.mode == "sentence":
            arr = [_text_vec(t, 3) for t in texts]
            return np.array(arr[0] if isinstance(payload, str) else arr)
        # token-level: 2 tokens per text
        arr = [[_text_vec(t, 3), [0.0, 0.0, 0.0]] for t in texts]
        return np.array(arr[0] if isinstance(payload, str) else arr)

    class InferenceClient:
        def __init__(self, **kw: Any) -> None:
            state.clients.append(kw)

        def feature_extraction(self, payload: Any, **kw: Any) -> Any:
            state.calls.append((payload, kw))
            return _result(payload)

    class AsyncInferenceClient(InferenceClient):
        async def feature_extraction(self, payload: Any, **kw: Any) -> Any:  # type: ignore[override]
            state.calls.append((payload, kw))
            return _result(payload)

    mod = types.ModuleType("huggingface_hub")
    mod.InferenceClient = InferenceClient  # type: ignore[attr-defined]
    mod.AsyncInferenceClient = AsyncInferenceClient  # type: ignore[attr-defined]
    _install(monkeypatch, "huggingface_hub", mod)
    return state


class TestHFInference:
    def test_sentence_level_batch(
        self, fake_hub: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_tok")
        emb = HuggingFaceInferenceEmbedder(batch_size=2, normalize=False)
        out = emb.embed(["a", "bb", "ccc"])
        assert out == [_text_vec("a", 3), _text_vec("bb", 3), _text_vec("ccc", 3)]
        assert fake_hub.clients[0] == {"model": "BAAI/bge-m3", "token": "hf_tok", "timeout": 60.0}
        assert fake_hub.calls[0] == (["a", "bb"], {"truncate": True})
        assert fake_hub.calls[1][0] == "ccc"  # single text sent as str

    def test_token_level_mean_pooled(self, fake_hub: types.SimpleNamespace) -> None:
        fake_hub.mode = "tokens"
        emb = HuggingFaceInferenceEmbedder(normalize=False)
        out = emb.embed(["ab", "c"])
        assert out == [[1.0, 1.5, 2.0], [0.5, 1.0, 1.5]]
        single = emb.embed_query("ab")
        assert single == [1.0, 1.5, 2.0]

    def test_tei_base_url_and_e5_prefix(self, fake_hub: types.SimpleNamespace) -> None:
        emb = HuggingFaceInferenceEmbedder(
            "intfloat/multilingual-e5-large", base_url="http://tei:8080", api_key="k"
        )
        emb.embed_query("q")
        assert fake_hub.clients[0]["base_url"] == "http://tei:8080"
        assert "model" not in fake_hub.clients[0]
        assert fake_hub.calls[0][0] == "query: q"

    async def test_async(self, fake_hub: types.SimpleNamespace) -> None:
        emb = HuggingFaceInferenceEmbedder(dimensions=2)
        out = await emb.aembed(["a", "b"])
        q = await emb.aembed_query("c")
        assert all(len(v) == 2 for v in [*out, q])

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "huggingface_hub")
        with pytest.raises(ImportError, match=r"ractogateway\[huggingface\]"):
            HuggingFaceInferenceEmbedder().embed(["x"])


# ---------------------------------------------------------------------------
# CohereEmbedder
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_cohere(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    log: list[Any] = []

    def _resp(kw: dict[str, Any]) -> Any:
        vecs = [_text_vec(t) for t in kw["texts"]]
        return types.SimpleNamespace(embeddings=types.SimpleNamespace(float_=vecs))

    class ClientV2:
        def __init__(self, **kw: Any) -> None:
            log.append(("client", kw))

        def embed(self, **kw: Any) -> Any:
            log.append(("embed", kw))
            return _resp(kw)

    class AsyncClientV2(ClientV2):
        async def embed(self, **kw: Any) -> Any:  # type: ignore[override]
            log.append(("aembed", kw))
            return {"embeddings": {"float": [_text_vec(t) for t in kw["texts"]]}}

    mod = types.ModuleType("cohere")
    mod.ClientV2 = ClientV2  # type: ignore[attr-defined]
    mod.AsyncClientV2 = AsyncClientV2  # type: ignore[attr-defined]
    _install(monkeypatch, "cohere", mod)
    return log


class TestCohere:
    def test_input_types_and_batch_cap(
        self, fake_cohere: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        monkeypatch.setenv("CO_API_KEY", "co-key")
        emb = CohereEmbedder(batch_size=500)
        out = emb.embed([f"t{i}" for i in range(100)])
        assert len(out) == 100
        calls = [c[1] for c in fake_cohere if c[0] == "embed"]
        assert [len(c["texts"]) for c in calls] == [96, 4]
        assert calls[0]["input_type"] == "search_document"
        assert calls[0]["embedding_types"] == ["float"]
        assert "output_dimension" not in calls[0]
        assert fake_cohere[0][1]["api_key"] == "co-key"
        emb.embed_query("q")
        assert fake_cohere[-1][1]["input_type"] == "search_query"

    def test_v4_output_dimension(self, fake_cohere: list[Any]) -> None:
        emb = CohereEmbedder("embed-v4.0", dimensions=2, api_key="k")
        v = emb.embed_query("abc")
        assert fake_cohere[-1][1]["output_dimension"] == 2
        assert len(v) == 2
        assert emb.dimension == 2

    def test_v3_dimensions_client_side(self, fake_cohere: list[Any]) -> None:
        emb = CohereEmbedder(dimensions=2, normalize=False, api_key="k")
        assert emb.embed(["ab"]) == [[2.0, 3.0]]
        assert "output_dimension" not in fake_cohere[-1][1]

    async def test_async(self, fake_cohere: list[Any]) -> None:
        emb = CohereEmbedder(api_key="k")
        out = await emb.aembed(["a"])
        q = await emb.aembed_query("b")
        assert len(out) == 1 and len(q) == 4
        assert fake_cohere[-1][1]["input_type"] == "search_query"

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "cohere")
        with pytest.raises(ImportError, match=r"ractogateway\[rag-cohere\]"):
            CohereEmbedder(api_key="k").embed(["x"])


# ---------------------------------------------------------------------------
# Jina / Mistral (httpx REST)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_httpx(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    log: list[Any] = []

    class _Resp:
        def __init__(self, body: dict[str, Any]) -> None:
            n = len(body["input"])
            # return out of order to exercise index sorting
            self._data = [
                {"index": i, "embedding": _text_vec(body["input"][i])} for i in reversed(range(n))
            ]

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"data": self._data}

    class Client:
        def __init__(self, **kw: Any) -> None:
            log.append(("client", kw))

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any]) -> _Resp:
            log.append(("post", url, json))
            return _Resp(json)

    class AsyncClient(Client):
        async def __aenter__(self) -> AsyncClient:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any]) -> _Resp:  # type: ignore[override]
            log.append(("apost", url, json))
            return _Resp(json)

    mod = types.ModuleType("httpx")
    mod.Client = Client  # type: ignore[attr-defined]
    mod.AsyncClient = AsyncClient  # type: ignore[attr-defined]
    mod.HTTPTransport = lambda retries: ("transport", retries)  # type: ignore[attr-defined]
    mod.AsyncHTTPTransport = lambda retries: ("atransport", retries)  # type: ignore[attr-defined]
    _install(monkeypatch, "httpx", mod)
    return log


class TestJina:
    def test_tasks_dimensions_batching(
        self, fake_httpx: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("JINA_API_KEY", "jk")
        emb = JinaEmbedder(batch_size=2, dimensions=256, normalize=False)
        out = emb.embed(["a", "bb", "ccc"])
        assert out == [_text_vec("a"), _text_vec("bb"), _text_vec("ccc")]  # index-sorted
        posts = [e for e in fake_httpx if e[0] == "post"]
        assert len(posts) == 2
        assert posts[0][1] == "https://api.jina.ai/v1/embeddings"
        assert posts[0][2] == {
            "model": "jina-embeddings-v3",
            "input": ["a", "bb"],
            "task": "retrieval.passage",
            "dimensions": 256,
        }
        client_kw = fake_httpx[0][1]
        assert client_kw["headers"]["Authorization"] == "Bearer jk"
        assert client_kw["transport"] == ("transport", 2)
        emb.embed_query("q")
        assert fake_httpx[-1][2]["task"] == "retrieval.query"
        assert emb.dimension == 256

    def test_late_chunking_documents_only(self, fake_httpx: list[Any]) -> None:
        emb = JinaEmbedder(api_key="k", late_chunking=True, max_retries=0)
        emb.embed(["a"])
        assert fake_httpx[-1][2]["late_chunking"] is True
        assert "transport" not in fake_httpx[0][1]
        emb.embed_query("q")
        assert "late_chunking" not in fake_httpx[-1][2]

    async def test_async(self, fake_httpx: list[Any]) -> None:
        emb = JinaEmbedder(api_key="k")
        out = await emb.aembed(["a", "b"])
        q = await emb.aembed_query("c")
        assert len(out) == 2 and abs(_norm(q) - 1.0) < 1e-6
        assert fake_httpx[-1][0] == "apost"
        assert fake_httpx[-1][2]["task"] == "retrieval.query"

    def test_missing_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "httpx")
        with pytest.raises(ImportError, match=r"ractogateway\[rag-http-embed\]"):
            JinaEmbedder(api_key="k").embed(["x"])


class TestMistral:
    def test_request_shape(self, fake_httpx: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MISTRAL_API_KEY", "mk")
        emb = MistralEmbedder(dimensions=2, normalize=False)
        assert emb.embed(["abc"]) == [[3.0, 4.0]]
        assert fake_httpx[-1][1] == "https://api.mistral.ai/v1/embeddings"
        assert fake_httpx[-1][2] == {"model": "mistral-embed", "input": ["abc"]}
        assert fake_httpx[0][1]["headers"]["Authorization"] == "Bearer mk"
        assert emb.embed_query("abc") == [3.0, 4.0]

    def test_codestral_output_dimension(self, fake_httpx: list[Any]) -> None:
        MistralEmbedder("codestral-embed", api_key="k", dimensions=256).embed(["x"])
        assert fake_httpx[-1][2]["output_dimension"] == 256

    async def test_async(self, fake_httpx: list[Any]) -> None:
        emb = MistralEmbedder(api_key="k")
        assert len(await emb.aembed(["a"])) == 1
        assert len(await emb.aembed_query("a")) == 4


# ---------------------------------------------------------------------------
# BedrockEmbedder
# ---------------------------------------------------------------------------


class _FakeBedrockClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def invoke_model(self, **kw: Any) -> dict[str, Any]:
        body = json.loads(kw["body"])
        self.calls.append({"modelId": kw["modelId"], "body": body})
        if "inputText" in body:
            payload: dict[str, Any] = {"embedding": _text_vec(body["inputText"])}
        else:
            vecs = [_text_vec(t) for t in body["texts"]]
            payload = {"embeddings": {"float": vecs} if "embedding_types" in body else vecs}
        return {"body": types.SimpleNamespace(read=lambda: json.dumps(payload).encode())}


class TestBedrock:
    def test_titan_one_call_per_text(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder(client=client, dimensions=512, max_concurrency=1)
        out = emb.embed(["a", "bb"])
        assert len(client.calls) == 2
        assert client.calls[0]["body"] == {"inputText": "a", "dimensions": 512, "normalize": True}
        assert all(abs(_norm(v) - 1.0) < 1e-6 for v in out)
        assert emb.dimension == 512

    def test_titan_parallel_preserves_order(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder(client=client, normalize=False, max_concurrency=4)
        texts = ["a" * i for i in range(1, 10)]
        assert emb.embed(texts) == [_text_vec(t) for t in texts]

    def test_titan_unsupported_dims_client_side(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder(client=client, dimensions=2, normalize=False)
        assert emb.embed_query("abc") == [3.0, 4.0]
        assert "dimensions" not in client.calls[0]["body"]

    def test_cohere_batches_and_input_type(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder("cohere.embed-multilingual-v3", client=client, batch_size=2)
        out = emb.embed(["a", "b", "c"])
        assert len(out) == 3
        assert [len(c["body"]["texts"]) for c in client.calls] == [2, 1]
        assert client.calls[0]["body"]["input_type"] == "search_document"
        emb.embed_query("q")
        assert client.calls[-1]["body"]["input_type"] == "search_query"

    def test_cohere_v4_inference_profile(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder("us.cohere.embed-v4:0", client=client, dimensions=256)
        emb.embed(["a"])
        body = client.calls[0]["body"]
        assert body["output_dimension"] == 256
        assert body["embedding_types"] == ["float"]
        assert client.calls[0]["modelId"] == "us.cohere.embed-v4:0"

    async def test_async(self) -> None:
        client = _FakeBedrockClient()
        emb = BedrockEmbedder("cohere.embed-multilingual-v3", client=client)
        assert len(await emb.aembed(["a", "b"])) == 2
        assert len(await emb.aembed_query("q")) == 4
        assert client.calls[-1]["body"]["input_type"] == "search_query"

    def test_unsupported_model(self) -> None:
        with pytest.raises(ValueError, match="Unsupported Bedrock"):
            BedrockEmbedder("meta.llama3")

    def test_missing_boto3(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _block(monkeypatch, "boto3")
        with pytest.raises(ImportError, match=r"ractogateway\[bedrock\]"):
            BedrockEmbedder().embed(["x"])

    def test_boto3_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_client = _FakeBedrockClient()
        seen: dict[str, Any] = {}

        class Session:
            def __init__(self, **kw: Any) -> None:
                seen["session"] = kw

            def client(self, name: str, **kw: Any) -> _FakeBedrockClient:
                seen["client"] = (name, kw)
                return fake_client

        mod = types.ModuleType("boto3")
        mod.Session = Session  # type: ignore[attr-defined]
        _install(monkeypatch, "boto3", mod)
        BedrockEmbedder(region_name="eu-west-1", profile_name="p").embed(["x"])
        assert seen["session"] == {"profile_name": "p"}
        assert seen["client"] == ("bedrock-runtime", {"region_name": "eu-west-1"})


# ---------------------------------------------------------------------------
# Existing providers: Google / Voyage / OpenAI query side
# ---------------------------------------------------------------------------


class TestExistingProviders:
    def _google_client(self, log: list[Any]) -> Any:
        def _resp(kw: dict[str, Any]) -> Any:
            embs = [types.SimpleNamespace(values=_text_vec(t)) for t in kw["contents"]]
            return types.SimpleNamespace(embeddings=embs)

        def embed_content(**kw: Any) -> Any:
            log.append(("sync", kw))
            return _resp(kw)

        async def aembed_content(**kw: Any) -> Any:
            log.append(("async", kw))
            return _resp(kw)

        return types.SimpleNamespace(
            models=types.SimpleNamespace(embed_content=embed_content),
            aio=types.SimpleNamespace(models=types.SimpleNamespace(embed_content=aembed_content)),
        )

    def test_google_task_types_and_dims(self, monkeypatch: pytest.MonkeyPatch) -> None:
        log: list[Any] = []
        emb = GoogleEmbedder(
            "gemini-embedding-001", api_key="k", task_type="RETRIEVAL_DOCUMENT", dimensions=768
        )
        monkeypatch.setattr(emb, "_make_client", lambda: self._google_client(log))
        emb.embed(["a"])
        emb.embed_query("q")
        assert log[0][1]["config"] == {
            "task_type": "RETRIEVAL_DOCUMENT",
            "output_dimensionality": 768,
        }
        assert log[1][1]["config"]["task_type"] == "RETRIEVAL_QUERY"
        assert emb.dimension == 768

    async def test_google_async_uses_aio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        log: list[Any] = []
        emb = GoogleEmbedder("gemini-embedding-001", api_key="k")
        monkeypatch.setattr(emb, "_make_client", lambda: self._google_client(log))
        assert len(await emb.aembed(["a", "b"])) == 2
        await emb.aembed_query("q")
        assert [e[0] for e in log] == ["async", "async"]
        assert "config" not in log[0][1]  # backward compatible: no task_type by default
        assert log[1][1]["config"] == {"task_type": "RETRIEVAL_QUERY"}

    def test_voyage_input_types(self, monkeypatch: pytest.MonkeyPatch) -> None:
        log: list[Any] = []

        class Client:
            def __init__(self, **kw: Any) -> None:
                pass

            def embed(self, **kw: Any) -> Any:
                log.append(kw)
                return types.SimpleNamespace(embeddings=[_text_vec(t) for t in kw["input"]])

        class AsyncClient(Client):
            async def embed(self, **kw: Any) -> Any:  # type: ignore[override]
                log.append(kw)
                return types.SimpleNamespace(embeddings=[_text_vec(t) for t in kw["input"]])

        mod = types.ModuleType("voyageai")
        mod.Client = Client  # type: ignore[attr-defined]
        mod.AsyncClient = AsyncClient  # type: ignore[attr-defined]
        _install(monkeypatch, "voyageai", mod)
        emb = VoyageEmbedder("voyage-3.5", api_key="k", dimensions=512)
        emb.embed(["a"])
        assert emb.embed_query("q") == _text_vec("q")
        assert log[0]["input_type"] == "document"
        assert log[0]["output_dimension"] == 512
        assert log[1]["input_type"] == "query"
        assert emb.dimension == 512

    async def test_voyage_async_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.test_voyage_input_types(monkeypatch)
        emb = VoyageEmbedder(api_key="k")
        assert await emb.aembed_query("q") == _text_vec("q")

    def test_openai_has_query_methods(self) -> None:
        emb = OpenAIEmbedder(api_key="k")
        assert callable(emb.embed_query) and callable(emb.aembed_query)


# ---------------------------------------------------------------------------
# Registry / factory
# ---------------------------------------------------------------------------


class TestFactory:
    @pytest.mark.parametrize(
        ("preset", "cls", "model"),
        [
            ("local-small", SentenceTransformerEmbedder, "intfloat/multilingual-e5-small"),
            ("local-base", SentenceTransformerEmbedder, "intfloat/multilingual-e5-base"),
            ("local-large", SentenceTransformerEmbedder, "BAAI/bge-m3"),
            (
                "local-minilm",
                SentenceTransformerEmbedder,
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            ("local-gte", SentenceTransformerEmbedder, "Alibaba-NLP/gte-multilingual-base"),
            ("local-qwen3", HuggingFaceLocalEmbedder, "Qwen/Qwen3-Embedding-0.6B"),
            ("local-transformers", HuggingFaceLocalEmbedder, "BAAI/bge-m3"),
            ("onnx", FastEmbedEmbedder, "intfloat/multilingual-e5-large"),
            ("ollama", OllamaEmbedder, "bge-m3"),
            ("hf-inference", HuggingFaceInferenceEmbedder, "BAAI/bge-m3"),
            ("cohere", CohereEmbedder, "embed-multilingual-v3.0"),
            ("cohere-v4", CohereEmbedder, "embed-v4.0"),
            ("jina", JinaEmbedder, "jina-embeddings-v3"),
            ("mistral", MistralEmbedder, "mistral-embed"),
            ("bedrock", BedrockEmbedder, "amazon.titan-embed-text-v2:0"),
            ("bedrock-cohere", BedrockEmbedder, "cohere.embed-multilingual-v3"),
            ("voyage", VoyageEmbedder, "voyage-3.5"),
            ("google", GoogleEmbedder, "gemini-embedding-001"),
            ("openai", OpenAIEmbedder, "text-embedding-3-large"),
        ],
    )
    def test_presets(self, preset: str, cls: type, model: str) -> None:
        emb = get_multilingual_embedder(preset)
        assert isinstance(emb, cls)
        assert emb._model_name == model if hasattr(emb, "_model_name") else emb._model == model
        spec = MULTILINGUAL_EMBEDDERS[preset]
        assert emb.dimension == spec["dims"]

    def test_default_is_local_small(self) -> None:
        emb = get_multilingual_embedder()
        assert isinstance(emb, SentenceTransformerEmbedder)
        assert emb.query_prefix == "query: "

    def test_preset_kwargs_and_overrides(self) -> None:
        gte = get_multilingual_embedder("local-gte")
        assert gte._trust_remote_code is True
        qwen = get_multilingual_embedder("local-qwen3", device="cpu", dimensions=256)
        assert isinstance(qwen, HuggingFaceLocalEmbedder)
        assert qwen.pooling == "last_token"
        assert qwen.query_prefix.startswith("Instruct: ")
        assert qwen.dimension == 256
        custom = get_multilingual_embedder("local-small", model="/models/my-e5")
        assert custom.model == "/models/my-e5"

    def test_unknown_preset(self) -> None:
        with pytest.raises(ValueError, match="Unknown multilingual embedder preset"):
            get_multilingual_embedder("nope")

    def test_list_filter(self) -> None:
        local = list_multilingual_embedders(local=True)
        cloud = list_multilingual_embedders(local=False)
        assert "local-small" in local and "ollama" in local and "openai" not in local
        assert "cohere" in cloud and "local-small" not in cloud
        assert set(local) | set(cloud) == set(MULTILINGUAL_EMBEDDERS)

    def test_registry_shape(self) -> None:
        for spec in MULTILINGUAL_EMBEDDERS.values():
            assert {"class", "provider", "model", "dims", "local", "languages", "extra"} <= set(
                spec
            )

    def test_rag_package_exports(self) -> None:
        from ractogateway import rag

        for name in (
            "SentenceTransformerEmbedder",
            "HuggingFaceLocalEmbedder",
            "get_multilingual_embedder",
            "download_embedding_model",
        ):
            assert hasattr(rag, name)
