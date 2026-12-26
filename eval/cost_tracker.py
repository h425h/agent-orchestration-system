# eval/cost_tracker.py
import logging
from typing import Any, Dict, List

from pydantic import BaseModel

from runtime.pricing import cost_usd, normalize_model_id  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

class RunUsageRecord(BaseModel):
    """Stores token and latency usage for a single agent node execution."""
    agent_role: str
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float = 0.0
    priced: bool = True  # False when the model has no entry in runtime/pricing.py (cost is unknown, not zero)


class CostTracker:
    """Tracks token consumption, Bedrock USD spend, and latency per run and agent."""

    def __init__(self):
        self._runs: Dict[str, List[RunUsageRecord]] = {}
        self._escalation_counts: Dict[str, int] = {}

    def record_usage(
        self,
        run_id: str,
        agent_role: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float
    ) -> RunUsageRecord:
        """Computes USD cost and stores usage record for the run."""
        if run_id not in self._runs:
            self._runs[run_id] = []

        cost = cost_usd(model_id, input_tokens, output_tokens)
        if cost is None:
            # Never silently price an unknown model at another model's rate.
            logger.warning("No Bedrock rate for model '%s'; cost recorded as unpriced.", model_id)

        record = RunUsageRecord(
            agent_role=agent_role,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost or 0.0, 8),
            priced=cost is not None,
        )
        self._runs[run_id].append(record)
        return record

    def record_run(self, run_id: str, calls: list) -> None:
        """Replace a run's records with the LLMCalls its RunContext measured. Safe to call again."""
        self._runs[run_id] = []
        for c in calls:
            record = self.record_usage(run_id, c.role, c.model_id, c.input_tokens, c.output_tokens, c.latency_ms)
            if c.cached:
                record.cost_usd = 0.0

    def record_escalation(self, run_id: str):
        self._escalation_counts[run_id] = self._escalation_counts.get(run_id, 0) + 1

    def get_run_summary(self, run_id: str) -> Dict[str, Any]:
        """Aggregates cost and token attribution by agent role."""
        records = self._runs.get(run_id, [])
        total_cost = sum(r.cost_usd for r in records)
        total_input_tokens = sum(r.input_tokens for r in records)
        total_output_tokens = sum(r.output_tokens for r in records)
        total_latency_ms = sum(r.latency_ms for r in records)

        by_agent = {}
        for r in records:
            if r.agent_role not in by_agent:
                by_agent[r.agent_role] = {
                    "cost_usd": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "invocations": 0,
                }
            by_agent[r.agent_role]["cost_usd"] = round(by_agent[r.agent_role]["cost_usd"] + r.cost_usd, 6)
            by_agent[r.agent_role]["input_tokens"] += r.input_tokens
            by_agent[r.agent_role]["output_tokens"] += r.output_tokens
            by_agent[r.agent_role]["invocations"] += 1

        return {
            "run_id": run_id,
            "total_cost_usd": round(total_cost, 6),
            "total_tokens": total_input_tokens + total_output_tokens,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_latency_ms": round(total_latency_ms, 2),
            "escalations": self._escalation_counts.get(run_id, 0),
            "llm_calls": len(records),
            "unpriced_calls": sum(1 for r in records if not r.priced),
            "by_agent": by_agent,
        }


# Global cost tracker instance
cost_tracker = CostTracker()