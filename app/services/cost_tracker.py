from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.base import BudgetExceededError
from app.config import Settings
from app.db.models import CostLog


class CostTracker:
    """Tracks per-call AI usage and enforces daily budget / per-run call limits."""

    def __init__(self, db: Session, settings: Settings) -> None:
        self._db = db
        self._settings = settings

    def check_budget(self, tenant_id: str, calls_so_far_in_run: int = 0) -> None:
        """Raise BudgetExceededError if the tenant hit the daily spend or run call cap."""
        if calls_so_far_in_run >= self._settings.max_ai_calls_per_run:
            raise BudgetExceededError(
                f"Per-run AI call limit reached ({calls_so_far_in_run} >= {self._settings.max_ai_calls_per_run})"
            )

        since = datetime.now(timezone.utc) - timedelta(hours=24)
        total_today = self._db.scalar(
            select(func.coalesce(func.sum(CostLog.estimated_cost_usd), 0.0)).where(
                CostLog.tenant_id == tenant_id,
                CostLog.created_at >= since,
            )
        )
        if float(total_today or 0.0) >= self._settings.daily_budget_usd:
            raise BudgetExceededError(
                f"Daily AI budget exhausted for tenant '{tenant_id}' "
                f"(${float(total_today):.6f} >= ${self._settings.daily_budget_usd:.2f})"
            )

    def record(
        self,
        *,
        tenant_id: str,
        operation: str,
        resource_type: str,
        resource_id: int,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        provider_mode: str,
        batch_job_id: Optional[int] = None,
    ) -> CostLog:
        """Persist a single attributed AI call cost entry."""
        entry = CostLog(
            tenant_id=tenant_id,
            batch_job_id=batch_job_id,
            operation=operation,
            resource_type=resource_type,
            resource_id=resource_id,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
            provider_mode=provider_mode,
        )
        self._db.add(entry)
        self._db.flush()
        return entry

    def list_logs(self, tenant_id: str, limit: int = 100) -> List[CostLog]:
        stmt = (
            select(CostLog)
            .where(CostLog.tenant_id == tenant_id)
            .order_by(CostLog.id.desc())
            .limit(limit)
        )
        return list(self._db.scalars(stmt).all())

    def summarize(self, tenant_id: str) -> Dict[str, Any]:
        logs = list(
            self._db.scalars(select(CostLog).where(CostLog.tenant_id == tenant_id)).all()
        )
        total_cost = round(sum(l.estimated_cost_usd for l in logs), 8)
        total_in = sum(l.input_tokens for l in logs)
        total_out = sum(l.output_tokens for l in logs)
        by_op: Dict[str, Dict[str, Any]] = {}
        for entry in logs:
            bucket = by_op.setdefault(
                entry.operation,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += entry.input_tokens
            bucket["output_tokens"] += entry.output_tokens
            bucket["estimated_cost_usd"] = round(
                bucket["estimated_cost_usd"] + entry.estimated_cost_usd, 8
            )

        remaining = max(0.0, round(self._settings.daily_budget_usd - total_cost, 8))
        return {
            "tenant_id": tenant_id,
            "total_calls": len(logs),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_estimated_cost_usd": total_cost,
            "daily_budget_usd": self._settings.daily_budget_usd,
            "budget_remaining_usd": remaining,
            "by_operation": by_op,
        }
