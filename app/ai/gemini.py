from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from pydantic import ValidationError

from app.ai.base import AIProviderError, EmbeddingResult, InvalidModelOutputError, VisionResult
from app.schemas.vision import ImageCategory, VisionMetadata

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Reference pricing (USD per 1M tokens) used for cost attribution even on free tier.
FLASH_INPUT_USD_PER_M = 0.15
FLASH_OUTPUT_USD_PER_M = 0.60
EMBED_INPUT_USD_PER_M = 0.15

VISION_PROMPT = """Inspect this image carefully and return structured metadata as JSON.
Rules:
1. Identify the primary subject accurately using common English names (e.g., "red fox", "gray wolf", "domestic dog", "brown bear", "white-tailed deer", "forest landscape").
2. Choose category strictly from: animal, landscape, technology, food, architecture, other.
3. Provide 2-6 specific visual attributes (e.g., "orange fur", "bushy tail", "woodland").
4. Write one concise factual caption describing what is visibly in the image.
5. Set confidence between 0.0 and 1.0 honestly: if the image is blurry, dark, abstract, obscured, or ambiguous, set confidence below 0.60.
"""


class GeminiAIProvider:
    """Google Gemini Flash vision + Gemini Embeddings provider via REST API."""

    def __init__(
        self,
        api_key: str,
        vision_model: str = "gemini-2.5-flash",
        embed_model: str = "gemini-embedding-001",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._vision_model = vision_model
        self._embed_model = embed_model
        self._timeout = timeout_seconds

    def analyze_image(
        self,
        image_path: str,
        filename: str,
        source_hint: Optional[str] = None,
    ) -> VisionResult:
        path = Path(image_path)
        if not path.is_file():
            raise AIProviderError(f"Image file not found at {image_path}")

        mime_type, _ = mimetypes.guess_type(path.name)
        mime_type = mime_type or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")

        response_schema: Dict[str, Any] = {
            "type": "OBJECT",
            "properties": {
                "subject": {"type": "STRING"},
                "category": {
                    "type": "STRING",
                    "enum": [c.value for c in ImageCategory],
                },
                "attributes": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
                "caption": {"type": "STRING"},
                "confidence": {"type": "NUMBER"},
            },
            "required": ["subject", "category", "attributes", "caption", "confidence"],
        }

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": VISION_PROMPT},
                        {"inlineData": {"mimeType": mime_type, "data": encoded}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }

        url = f"{GEMINI_API_BASE}/models/{self._vision_model}:generateContent"
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise AIProviderError(f"Gemini vision network error: {type(exc).__name__}") from exc

        if resp.status_code >= 400:
            raise AIProviderError(f"Gemini vision HTTP {resp.status_code}: {resp.text[:200]}")

        body = resp.json()
        candidates = body.get("candidates") or []
        if not candidates:
            raise InvalidModelOutputError("Gemini returned no candidates")

        parts = (candidates[0].get("content") or {}).get("parts") or []
        raw_text = "".join(p.get("text", "") for p in parts).strip()
        if not raw_text:
            raise InvalidModelOutputError("Gemini returned empty text payload")

        try:
            metadata = VisionMetadata.model_validate_json(raw_text)
        except ValidationError as exc:
            raise InvalidModelOutputError(f"Vision schema validation failed: {exc}") from exc

        usage = body.get("usageMetadata") or {}
        in_tokens = int(usage.get("promptTokenCount") or 258)
        out_tokens = int(usage.get("candidatesTokenCount") or 64)
        cost = round(
            (in_tokens / 1_000_000) * FLASH_INPUT_USD_PER_M
            + (out_tokens / 1_000_000) * FLASH_OUTPUT_USD_PER_M,
            8,
        )

        return VisionResult(
            metadata=metadata,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=cost,
            model_name=self._vision_model,
            provider_mode="gemini",
        )

    def embed_text(self, text: str, task_type: str = "SEMANTIC_SIMILARITY") -> EmbeddingResult:
        payload = {
            "model": f"models/{self._embed_model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        url = f"{GEMINI_API_BASE}/models/{self._embed_model}:embedContent"
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise AIProviderError(f"Gemini embedding network error: {type(exc).__name__}") from exc

        if resp.status_code >= 400:
            raise AIProviderError(f"Gemini embedding HTTP {resp.status_code}: {resp.text[:200]}")

        body = resp.json()
        values: List[float] = (body.get("embedding") or {}).get("values") or []
        if not values:
            raise InvalidModelOutputError("Gemini embedding returned empty vector")

        in_tokens = max(1, len(text.split()) * 2)
        cost = round((in_tokens / 1_000_000) * EMBED_INPUT_USD_PER_M, 8)
        return EmbeddingResult(
            vector=[float(v) for v in values],
            input_tokens=in_tokens,
            estimated_cost_usd=cost,
            model_name=self._embed_model,
            provider_mode="gemini",
        )
