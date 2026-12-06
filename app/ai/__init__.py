"""AI provider abstractions and implementations."""

from app.ai.base import (
    AIProviderBundle,
    AIProviderError,
    BudgetExceededError,
    EmbeddingResult,
    InvalidModelOutputError,
    VisionResult,
)
from app.ai.deterministic import DeterministicAIProvider
from app.ai.gemini import GeminiAIProvider
from app.config import Settings


def build_ai_provider(settings: Settings) -> AIProviderBundle:
    """Instantiate the configured AI provider bundle."""
    if settings.ai_provider == "gemini":
        api_key = settings.gemini_api_key.get_secret_value().strip()
        if not api_key or api_key == "your_google_ai_studio_free_tier_key_here":
            raise AIProviderError(
                "AI_PROVIDER=gemini requires a valid GEMINI_API_KEY in environment/.env"
            )
        return GeminiAIProvider(
            api_key=api_key,
            vision_model=settings.gemini_vision_model,
            embed_model=settings.gemini_embed_model,
        )
    return DeterministicAIProvider()


__all__ = [
    "AIProviderBundle",
    "AIProviderError",
    "BudgetExceededError",
    "DeterministicAIProvider",
    "EmbeddingResult",
    "GeminiAIProvider",
    "InvalidModelOutputError",
    "VisionResult",
    "build_ai_provider",
]
