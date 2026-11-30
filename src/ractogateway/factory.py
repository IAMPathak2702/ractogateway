"""One-string model selection — ``"provider/model"`` → a ready developer kit.

Instead of importing one of six kit classes, name the model::

    import ractogateway as rg

    kit = rg.get_kit("anthropic/claude-sonnet-5-5")
    kit = rg.get_kit("groq/llama-3.3-70b-versatile")      # OpenAI-compatible preset
    kit = rg.get_kit("gpt-4o")                            # provider inferred from the name

    response = rg.chat("openai/gpt-4o", "Explain Python generators.")
    print(response.content, response.cost_usd)

Native providers: ``openai``, ``anthropic``, ``google`` (alias ``gemini``),
``bedrock``, ``ollama``, ``huggingface`` (alias ``hf``).

OpenAI-compatible presets (served through the OpenAI kit with the right
base URL and API-key environment variable): see :data:`PROVIDER_PRESETS`,
plus ``azure`` (Azure OpenAI v1 API, needs ``AZURE_OPENAI_ENDPOINT``).

Any extra keyword argument is passed to the kit constructor
(``default_prompt=``, ``retry=``, ``exact_cache=``, ``tracer=`` ...).
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple

from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.base import LLMResponse


class ProviderPreset(NamedTuple):
    """An OpenAI-compatible endpoint: its base URL and API-key env variable."""

    base_url: str
    api_key_env: str


#: OpenAI-compatible providers reachable through the OpenAI kit.
PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "groq": ProviderPreset("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ProviderPreset("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ProviderPreset("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "xai": ProviderPreset("https://api.x.ai/v1", "XAI_API_KEY"),
    "openrouter": ProviderPreset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ProviderPreset("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "fireworks": ProviderPreset("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "perplexity": ProviderPreset("https://api.perplexity.ai", "PERPLEXITY_API_KEY"),
    "cerebras": ProviderPreset("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
}

_NATIVE_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "google": "google",
    "gemini": "google",
    "bedrock": "bedrock",
    "ollama": "ollama",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "azure": "azure",
}

_OPENAI_PREFIXES = ("gpt-", "chatgpt-", "o1", "o3", "o4", "text-embedding-", "davinci", "babbage")


class ModelSpec(NamedTuple):
    """A parsed model string."""

    provider: str
    model: str


def known_providers() -> list[str]:
    """Every provider prefix :func:`get_kit` accepts."""
    return sorted({*_NATIVE_ALIASES, *PROVIDER_PRESETS})


def parse_model_string(model_string: str) -> ModelSpec:
    """Split ``"provider/model"`` into its parts, inferring the provider when omitted.

    ``"meta-llama/Llama-3.2-3B"`` is **not** guessed as Hugging Face: write
    ``"huggingface/meta-llama/Llama-3.2-3B"``.

    Raises
    ------
    ValueError
        When the string is empty or the provider cannot be determined.
    """
    text = model_string.strip()
    if not text:
        raise ValueError("Model string is empty. Example: 'openai/gpt-4o'.")
    head, sep, rest = text.partition("/")
    key = head.lower()
    if sep and rest:
        if key in _NATIVE_ALIASES:
            return ModelSpec(_NATIVE_ALIASES[key], rest)
        if key in PROVIDER_PRESETS:
            return ModelSpec(key, rest)
    lowered = text.lower()
    if lowered.startswith(_OPENAI_PREFIXES):
        return ModelSpec("openai", text)
    if lowered.startswith("claude"):
        return ModelSpec("anthropic", text)
    if lowered.startswith("gemini"):
        return ModelSpec("google", text)
    if lowered.startswith(("anthropic.", "amazon.", "meta.", "mistral.", "cohere.", "ai21.")) or (
        lowered[:3] in ("us.", "eu.") and "." in lowered[3:]
    ):
        return ModelSpec("bedrock", text)
    raise ValueError(
        f"Cannot tell which provider serves {model_string!r}. Prefix it with one of "
        f"{', '.join(known_providers())} — e.g. 'openai/{text}'."
    )


def get_kit(model_string: str, **kwargs: Any) -> Any:
    """Build the developer kit that serves *model_string*.

    Parameters
    ----------
    model_string:
        ``"provider/model"`` (or a bare model name whose provider is obvious,
        such as ``"gpt-4o"`` or ``"claude-sonnet-5-5"``).
    **kwargs:
        Passed to the kit constructor.  For OpenAI-compatible presets,
        ``api_key`` defaults to the preset's environment variable and
        ``base_url`` to the preset's URL.

    Returns
    -------
    Any
        An ``OpenAIDeveloperKit``, ``AnthropicDeveloperKit``,
        ``GoogleDeveloperKit``, ``BedrockDeveloperKit``,
        ``OllamaDeveloperKit`` or ``HuggingFaceDeveloperKit``.
    """
    spec = parse_model_string(model_string)
    provider, model = spec.provider, spec.model

    if provider == "openai":
        from ractogateway.openai_developer_kit import OpenAIDeveloperKit

        return OpenAIDeveloperKit(model=model, **kwargs)
    if provider in PROVIDER_PRESETS:
        from ractogateway.openai_developer_kit import OpenAIDeveloperKit

        preset = PROVIDER_PRESETS[provider]
        kwargs.setdefault("base_url", preset.base_url)
        if kwargs.get("api_key") is None:
            kwargs["api_key"] = os.environ.get(preset.api_key_env)
        if not kwargs["api_key"]:
            raise ValueError(
                f"No API key for {provider!r}: pass api_key= or set {preset.api_key_env}."
            )
        return OpenAIDeveloperKit(model=model, **kwargs)
    if provider == "azure":
        from ractogateway.openai_developer_kit import OpenAIDeveloperKit

        if kwargs.get("base_url") is None:
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            if not endpoint:
                raise ValueError(
                    "Azure OpenAI needs base_url= or AZURE_OPENAI_ENDPOINT "
                    "(e.g. https://my-resource.openai.azure.com)."
                )
            kwargs["base_url"] = endpoint.rstrip("/") + "/openai/v1/"
        if kwargs.get("api_key") is None:
            kwargs["api_key"] = os.environ.get("AZURE_OPENAI_API_KEY")
        return OpenAIDeveloperKit(model=model, **kwargs)
    if provider == "anthropic":
        from ractogateway.anthropic_developer_kit import AnthropicDeveloperKit

        return AnthropicDeveloperKit(model=model, **kwargs)
    if provider == "google":
        from ractogateway.google_developer_kit import GoogleDeveloperKit

        return GoogleDeveloperKit(model=model, **kwargs)
    if provider == "bedrock":
        from ractogateway.bedrock_developer_kit import BedrockDeveloperKit

        return BedrockDeveloperKit(model=model, **kwargs)
    if provider == "ollama":
        from ractogateway.ollama_developer_kit import OllamaDeveloperKit

        return OllamaDeveloperKit(model=model, **kwargs)
    if provider == "huggingface":
        from ractogateway.huggingface_developer_kit import HuggingFaceDeveloperKit

        return HuggingFaceDeveloperKit(model=model, **kwargs)
    raise ValueError(f"Unsupported provider {provider!r}.")  # pragma: no cover


def _as_config(message: str | ChatConfig, config_fields: dict[str, Any]) -> ChatConfig:
    if isinstance(message, ChatConfig):
        if config_fields:
            return message.model_copy(update=config_fields)
        return message
    return ChatConfig(user_message=message, **config_fields)


def _split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate ChatConfig fields from kit-constructor arguments."""
    config_keys = set(ChatConfig.model_fields)
    cfg = {k: v for k, v in kwargs.items() if k in config_keys}
    kit = {k: v for k, v in kwargs.items() if k not in config_keys}
    return cfg, kit


def chat(model_string: str, message: str | ChatConfig, **kwargs: Any) -> LLMResponse:
    """One-call chat: ``rg.chat("anthropic/claude-sonnet-5-5", "Hello")``.

    Keyword arguments that are :class:`~ractogateway._models.chat.ChatConfig`
    fields (``temperature``, ``max_tokens``, ``response_model`` ...) go to
    the call; everything else goes to the kit constructor.
    """
    cfg, kit_kwargs = _split_kwargs(kwargs)
    kit = get_kit(model_string, **kit_kwargs)
    response: LLMResponse = kit.chat(_as_config(message, cfg))
    return response


async def achat(model_string: str, message: str | ChatConfig, **kwargs: Any) -> LLMResponse:
    """Async variant of :func:`chat`."""
    cfg, kit_kwargs = _split_kwargs(kwargs)
    kit = get_kit(model_string, **kit_kwargs)
    response: LLMResponse = await kit.achat(_as_config(message, cfg))
    return response


__all__ = [
    "PROVIDER_PRESETS",
    "ModelSpec",
    "ProviderPreset",
    "achat",
    "chat",
    "get_kit",
    "known_providers",
    "parse_model_string",
]
