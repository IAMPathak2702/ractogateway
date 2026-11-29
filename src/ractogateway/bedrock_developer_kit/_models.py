"""Pydantic models for Bedrock-specific (non-chat) operations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ImageGenerationConfig(BaseModel):
    """Input for :meth:`BedrockDeveloperKit.generate_image`.

    Works with Amazon Nova Canvas / Titan Image Generator (``TEXT_IMAGE``
    task) and Stability AI models (SD3.x, Stable Image Core / Ultra).
    """

    prompt: str = Field(..., min_length=1, max_length=10_000)
    model: str | None = Field(default=None, description="Override the kit's image model.")
    negative_prompt: str | None = Field(default=None, max_length=10_000)
    number_of_images: int = Field(default=1, ge=1, le=5)
    width: int = Field(default=1024, ge=256, le=4096)
    height: int = Field(default=1024, ge=256, le=4096)
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
    cfg_scale: float | None = Field(default=None, ge=1.1, le=10.0)
    quality: str | None = Field(default=None, description="Nova/Titan: 'standard' or 'premium'.")
    aspect_ratio: str | None = Field(
        default=None, description="Stability: e.g. '1:1', '16:9' (width/height ignored)."
    )
    extra: dict[str, Any] = Field(
        default_factory=dict, description="Merged into the request body verbatim."
    )


class ImageGenerationResponse(BaseModel):
    """Generated images as raw bytes (PNG/JPEG as returned by the model)."""

    images: list[bytes]
    model: str
    raw: Any = Field(default=None)

    model_config = {"arbitrary_types_allowed": True}


class RerankConfig(BaseModel):
    """Input for :meth:`BedrockDeveloperKit.rerank`."""

    query: str = Field(..., min_length=1)
    documents: list[str] = Field(..., min_length=1, max_length=1000)
    top_n: int | None = Field(default=None, ge=1)
    model: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: str


class RerankResponse(BaseModel):
    """Documents sorted by descending relevance."""

    results: list[RerankResult]
    model: str


class BedrockModelInfo(BaseModel):
    """One entry from :meth:`BedrockDeveloperKit.list_models`."""

    model_id: str
    provider: str = ""
    name: str = ""
    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)
    streaming: bool = False
    inference_types: list[str] = Field(default_factory=list)
    is_inference_profile: bool = False
