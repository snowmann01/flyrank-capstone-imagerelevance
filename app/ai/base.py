from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol

from app.schemas.vision import VisionMetadata


class AIProviderError(Exception):
    """Base exception for AI provider failures."""


class InvalidModelOutputError(AIProviderError):
    """Raised when a model response fails JSON parsing or Pydantic schema validation."""


class BudgetExceededError(AIProviderError):
    """Raised when the configured daily budget or per-run call cap would be exceeded."""


@dataclass(frozen=True)
class VisionResult:
    """Validated vision tagging output with usage metadata."""

    metadata: VisionMetadata
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    model_name: str
    provider_mode: str


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding output with usage metadata."""

    vector: List[float]
    input_tokens: int
    estimated_cost_usd: float
    model_name: str
    provider_mode: str


class AIProviderBundle(Protocol):
    """Protocol implemented by Gemini and deterministic AI providers."""

    def analyze_image(
        self,
        image_path: str,
        filename: str,
        source_hint: Optional[str] = None,
    ) -> VisionResult:
        """Analyze an image and return schema-validated VisionMetadata."""

    def embed_text(self, text: str, task_type: str = "SEMANTIC_SIMILARITY") -> EmbeddingResult:
        """Generate a normalized embedding vector for text."""
