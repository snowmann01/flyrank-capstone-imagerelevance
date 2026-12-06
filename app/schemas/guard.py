from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class GuardDecision(BaseModel):
    """Structured outcome from the Mismatch Guard safety layer."""

    passed: bool
    reason: str
    failed_checks: List[str] = Field(default_factory=list)
    similarity_score: float
    vision_confidence: float
    expected_subject: Optional[str] = None
    expected_category: Optional[str] = None
    detected_subject: str
    detected_category: str
    thresholds: Dict[str, float] = Field(default_factory=dict)
