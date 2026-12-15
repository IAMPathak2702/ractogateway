"""Unit tests for hardened-core modules with thin coverage.

SSRF-safe fetching (``_security``), cache keys and the exact cache, the
provider factory, the client cache, deprecation helpers and the structured
output autofill helpers.  No network: DNS and HTTP are faked.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import time
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar

import pytest
from pydantic import BaseModel, Field

from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.base import LLMResponse

# ---------------------------------------------------------------------------
# _security: URL validation and safe fetching
# ---------------------------------------------------------------------------


def _fake_dns(monkeypatch: pytest.MonkeyPatch, ip: str) -> None:
    def getaddrinfo(host: str, port: int, *a: Any, **k: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr("ractogateway._security.socket.getaddrinfo", getaddrinfo)


class TestValidatePublicUrl:
    @pytest.mark.parametrize(
        ("url", "match"),
        [
            ("", "non-empty"),
            ("ftp://example.com/x", "scheme"),
            ("file:///etc/passwd", "scheme"),
            ("http://user:pw@example.com/", "credentials"),
            ("http:///nohost", "no host"),
            ("http://example.com:99999/", "port"),
        ],
    )
    def test_rejects_bad_urls(self, url: str, match: str) -> None:
        from ractogateway._security import UnsafeURLError, validate_public_url

        with pytest.raises(UnsafeURLError, match=match):
            validate_public_url(url, allow_private=False)

    @pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "fc00::1"])
    def test_rejects_private_addresses(self, monkeypatch: pytest.MonkeyPatch, ip: str) -> None:
        from ractogateway._security import UnsafeURLError, validate_public_url

        _fake_dns(monkeypatch, ip)
        with pytest.raises(UnsafeURLError, match="non-public"):
            validate_public_url("https://example.com/", allow_private=False)

    def test_rejects_ipv4_mapped_and_6to4_private(self) -> None:
        import ipaddress

        from ractogateway._security import _is_public_ip

        assert not _is_public_ip(ipaddress.ip_address("::ffff:127.0.0.1"))
        assert not _is_public_ip(ipaddress.ip_address("2002:0a00:0001::1"))  # 6to4 of 10.0.0.1
        assert _is_public_ip(ipaddress.ip_address("8.8.8.8"))

    def test_unresolvable_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ractogateway._security import UnsafeURLError, validate_public_url

        def boom(*a: Any, **k: Any) -> Any:
            raise socket.gaierror("nope")

        monkeypatch.setattr("ractogateway._security.socket.getaddrinfo", boom)
        with pytest.raises(UnsafeURLError, match="resolve"):
            validate_public_url("https://nowhere.invalid/", allow_private=False)

    def test_public_and_private_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ractogateway._security import validate_public_url

        _fake_dns(monkeypatch, "93.184.216.34")
        assert validate_public_url(" https://example.com/a ") == "https://example.com/a"
        monkeypatch.setenv("RACTOGATEWAY_ALLOW_PRIVATE_URLS", "1")
        assert validate_public_url("http://localhost/") == "http://localhost/"


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    httpx = pytest.importorskip("httpx")
    routes: dict[str, Any] = {}

    def handler(request: Any) -> Any:
        status, headers, body = routes[str(request.url)]
        return httpx.Response(status, headers=headers, content=body)

    real_client = httpx.Client

    def client(*a: Any, **k: Any) -> Any:
        k["transport"] = httpx.MockTransport(handler)
        return real_client(*a, **k)

    monkeypatch.setattr(httpx, "Client", client)
    _fake_dns(monkeypatch, "93.184.216.34")
    return routes


class TestSafeHttp:
    def test_get_follows_validated_redirects(self, fake_http: dict[str, Any]) -> None:
        from ractogateway._security import safe_http_get

        fake_http["https://a.example/"] = (302, {"location": "/b"}, b"")
        fake_http["https://a.example/b"] = (200, {}, b"hello")
        assert safe_http_get("https://a.example/") == "hello"

    def test_get_size_cap_and_redirect_cap(self, fake_http: dict[str, Any]) -> None:
        from ractogateway._security import UnsafeURLError, safe_http_get

        fake_http["https://a.example/big"] = (200, {}, b"x" * 100)
        with pytest.raises(UnsafeURLError, match="exceeds"):
            safe_http_get("https://a.example/big", max_bytes=10)
        fake_http["https://a.example/loop"] = (302, {"location": "/loop"}, b"")
        with pytest.raises(UnsafeURLError, match="redirects"):
            safe_http_get("https://a.example/loop", max_redirects=2)

    def test_download_writes_and_cleans_up(
        self, fake_http: dict[str, Any], tmp_path: Path
    ) -> None:
        from ractogateway._security import UnsafeURLError, safe_http_download

        fake_http["https://a.example/f"] = (200, {}, b"data")
        dest = safe_http_download("https://a.example/f", tmp_path / "f.bin", max_bytes=10)
        assert dest.read_bytes() == b"data"

        fake_http["https://a.example/huge"] = (200, {"content-length": "999"}, b"x" * 999)
        with pytest.raises(UnsafeURLError):
            safe_http_download("https://a.example/huge", tmp_path / "h.bin", max_bytes=10)
        assert not (tmp_path / "h.bin").exists()

        fake_http["https://a.example/lying"] = (200, {}, b"x" * 50)
        with pytest.raises(UnsafeURLError):
            safe_http_download("https://a.example/lying", tmp_path / "l.bin", max_bytes=10)
        assert not (tmp_path / "l.bin").exists()

    def test_iter_files_within_skips_escapes(self, tmp_path: Path) -> None:
        from ractogateway._security import iter_files_within

        (tmp_path / "in").mkdir()
        (tmp_path / "in" / "a.txt").write_text("a")
        (tmp_path / "secret.txt").write_text("s")
        # Symlinks need privileges on some Windows setups.
        with contextlib.suppress(OSError):
            (tmp_path / "in" / "link.txt").symlink_to(tmp_path / "secret.txt")
        found = {p.name for p in iter_files_within(tmp_path / "in", "*.txt")}
        assert found == {"a.txt"}


# ---------------------------------------------------------------------------
# Cache keys and the exact cache
# ---------------------------------------------------------------------------


class TestCacheKeys:
    def test_fingerprint_covers_tools_attachments_and_model(self) -> None:
        from ractogateway.cache._keys import request_fingerprint, request_scope
        from ractogateway.prompts.engine import RactoFile
        from ractogateway.tools.registry import ToolRegistry

        reg = ToolRegistry()

        @reg.register
        def lookup(q: str) -> str:
            """Look something up."""
            return q

        class Out(BaseModel):
            answer: str

        base = ChatConfig(user_message="hi")
        variants = [
            base,
            base.model_copy(update={"tools": reg}),
            base.model_copy(update={"attachments": [RactoFile.from_bytes(b"img", "image/png")]}),
            base.model_copy(update={"response_model": Out}),
            base.model_copy(update={"temperature": 0.9}),
        ]
        prints = {request_fingerprint(c, system_prompt="s", model="m") for c in variants}
        assert len(prints) == len(variants)
        assert request_fingerprint(base, system_prompt="s", model="m") != request_fingerprint(
            base, system_prompt="s", model="other"
        )
        scope = request_scope(base, system_prompt="s", model="m")
        assert scope == request_scope(base, system_prompt="s", model="m")

    def test_payload_helpers_tolerate_odd_inputs(self) -> None:
        from ractogateway.cache._keys import (
            _attachments_payload,
            _response_model_payload,
            _tools_payload,
        )

        class BadSchema:
            name = "x"
            description = "d"

            def to_json_schema(self) -> Any:
                raise TypeError("no")

        class Tools:
            schemas: ClassVar[list[Any]] = [BadSchema()]

        assert _tools_payload(None) == []
        assert _tools_payload(Tools())[0][0] == "x"

        class Att:
            data = "text"
            mime_type = "text/plain"

        assert _attachments_payload([Att()])[0].startswith("text/plain:")
        assert _response_model_payload(None) is None

        class NotAModel:
            pass

        assert _response_model_payload(NotAModel).endswith("NotAModel")


class TestExactCache:
    def test_legacy_api_lru_ttl_and_stats(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ractogateway.cache import ExactMatchCache

        cache = ExactMatchCache(max_size=2, ttl_seconds=10)
        r = LLMResponse(content="x")
        cache.put("q1", "s", "m", 0.0, 10, r)
        cache.put("q2", "s", "m", 0.0, 10, r)
        cache.put("q1", "s", "m", 0.0, 10, LLMResponse(content="y"))  # update, refresh
        cache.put("q3", "s", "m", 0.0, 10, r)  # evicts q2 (LRU)
        assert cache.get("q2", "s", "m", 0.0, 10) is None
        hit = cache.get("q1", "s", "m", 0.0, 10)
        assert hit is not None
        assert hit.content == "y"
        assert hit.cache_hit
        assert len(cache) == 2
        assert cache.invalidate("q3", "s", "m", 0.0, 10)
        assert not cache.invalidate("q3", "s", "m", 0.0, 10)

        real = time.monotonic
        monkeypatch.setattr("ractogateway.cache.exact_cache.time.monotonic", lambda: real() + 11)
        assert cache.get("q1", "s", "m", 0.0, 10) is None  # expired
        stats = cache.stats
        assert stats.hits == 1
        assert stats.misses == 2
        cache.clear()
        assert len(cache) == 0
        assert cache.stats.hits == 0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class _Kit:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def chat(self, config: ChatConfig) -> LLMResponse:
        return LLMResponse(content=f"{self.kwargs['model']}:{config.user_message}")

    async def achat(self, config: ChatConfig) -> LLMResponse:
        return self.chat(config)


@pytest.fixture
def fake_kits(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    for module, name in [
        ("ractogateway.openai_developer_kit", "OpenAIDeveloperKit"),
        ("ractogateway.anthropic_developer_kit", "AnthropicDeveloperKit"),
        ("ractogateway.google_developer_kit", "GoogleDeveloperKit"),
        ("ractogateway.bedrock_developer_kit", "BedrockDeveloperKit"),
        ("ractogateway.ollama_developer_kit", "OllamaDeveloperKit"),
        ("ractogateway.huggingface_developer_kit", "HuggingFaceDeveloperKit"),
    ]:
        monkeypatch.setattr(importlib.import_module(module), name, _Kit)


class TestFactory:
    @pytest.mark.parametrize(
        ("spec", "model"),
        [
            ("anthropic/claude-x", "claude-x"),
            ("google/gemini-x", "gemini-x"),
            ("bedrock/amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0"),
            ("ollama/llama3", "llama3"),
            ("huggingface/meta-llama/Llama-3", "meta-llama/Llama-3"),
            ("gpt-4o", "gpt-4o"),
        ],
    )
    def test_dispatch(self, fake_kits: None, spec: str, model: str) -> None:
        from ractogateway.factory import get_kit

        assert get_kit(spec).kwargs["model"] == model

    def test_azure(self, fake_kits: None, monkeypatch: pytest.MonkeyPatch) -> None:
        from ractogateway.factory import get_kit

        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
            get_kit("azure/gpt-4o")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r.openai.azure.com/")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
        kit = get_kit("azure/gpt-4o")
        assert kit.kwargs["base_url"] == "https://r.openai.azure.com/openai/v1/"
        assert kit.kwargs["api_key"] == "k"

    def test_chat_and_achat_split_kwargs(self, fake_kits: None) -> None:
        from ractogateway.factory import achat, chat

        assert chat("anthropic/claude-x", "hi", temperature=0.5).content == "claude-x:hi"
        cfg = ChatConfig(user_message="yo")
        assert chat("anthropic/claude-x", cfg).content == "claude-x:yo"
        assert chat("anthropic/claude-x", cfg, max_tokens=5).content == "claude-x:yo"
        out = asyncio.run(achat("google/gemini-x", "hey"))
        assert out.content == "gemini-x:hey"


# ---------------------------------------------------------------------------
# Client cache, deprecation helpers
# ---------------------------------------------------------------------------


class TestClientCache:
    def test_timeout_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ractogateway.adapters._client_cache import DEFAULT_REQUEST_TIMEOUT_S, request_timeout

        for raw, expected in [
            ("", DEFAULT_REQUEST_TIMEOUT_S),
            ("off", None),
            ("abc", DEFAULT_REQUEST_TIMEOUT_S),
            ("-5", None),
            ("12.5", 12.5),
        ]:
            monkeypatch.setenv("RACTOGATEWAY_REQUEST_TIMEOUT", raw)
            assert request_timeout() == expected

    def test_sync_async_and_clear(self) -> None:
        from ractogateway.adapters._client_cache import ClientCache

        cache = ClientCache()
        a = cache.sync(object)
        assert cache.sync(object) is a
        outside = cache.async_(object)  # no running loop: a fresh client

        async def inside() -> tuple[Any, Any]:
            return cache.async_(object), cache.async_(object)

        first, second = asyncio.run(inside())
        assert first is second
        assert outside is not first
        cleared = cache.clear()
        assert a in cleared
        assert cache.sync(object) is not a


class TestDeprecation:
    def test_decorator_warns_and_documents(self) -> None:
        from ractogateway._deprecation import RactoGatewayDeprecationWarning, deprecated

        @deprecated(since="0.4.3", removed_in="0.6.0", alternative="new()")
        def old(x: int) -> int:
            """Old."""
            return x * 2

        with pytest.warns(RactoGatewayDeprecationWarning, match="Use new\\(\\) instead"):
            assert old(2) == 4
        assert ".. deprecated:: 0.4.3" in (old.__doc__ or "")

    def test_is_a_deprecation_warning(self) -> None:
        from ractogateway._deprecation import RactoGatewayDeprecationWarning, warn_deprecated

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_deprecated("x", since="1", removed_in="2")
        assert issubclass(caught[0].category, DeprecationWarning)
        assert issubclass(RactoGatewayDeprecationWarning, DeprecationWarning)


# ---------------------------------------------------------------------------
# Structured-output autofill helpers
# ---------------------------------------------------------------------------


class TestValidationHelpers:
    def test_number_defaults_respect_bounds(self) -> None:
        from ractogateway._validation import _infer_number_default

        class M(BaseModel):
            a: Annotated[int, Field(gt=3, lt=10)]
            b: Annotated[float, Field(ge=1.5, le=1.0)]
            c: int

        f = M.model_fields
        assert _infer_number_default(f["a"], as_int=True) == 4
        assert _infer_number_default(f["b"], as_int=False) == 1.0
        assert _infer_number_default(f["c"], as_int=True) == 0

    def test_string_and_list_placeholders(self) -> None:
        from ractogateway._validation import (
            _extract_subject_from_user_message,
            _list_placeholder,
            _string_placeholder,
        )

        class M(BaseModel):
            title: Annotated[str, Field(min_length=12)]
            name: Annotated[str, Field(min_length=3)]
            tags: Annotated[list[str], Field(min_length=2)]
            nums: Annotated[list[int], Field(min_length=1)]
            flts: Annotated[list[float], Field(min_length=1)]
            flags: Annotated[list[bool], Field(min_length=1)]
            objs: Annotated[list[dict[str, Any]], Field(min_length=1)]
            empty: list[str]

        f = M.model_fields
        assert _extract_subject_from_user_message('summarise "Dune"') == "Dune"
        assert _extract_subject_from_user_message("hello") is None
        assert _string_placeholder("title", f["title"], 'about "Dune"').startswith("Dune")
        assert _string_placeholder("name", f["name"], "x") == "unknown"
        assert _list_placeholder(f["tags"], str) == ["unknown", "unknown"]
        assert _list_placeholder(f["nums"], int) == [0]
        assert _list_placeholder(f["flts"], float) == [0.0]
        assert _list_placeholder(f["flags"], bool) == [False]
        assert _list_placeholder(f["objs"], dict) == [{}]
        assert _list_placeholder(f["empty"], str) == []
