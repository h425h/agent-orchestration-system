"""
One run's identity, budget and usage.

The context travels in a ContextVar, which LangGraph copies into its worker threads, so parallel
agents share one budget and every model call is charged to the agent that made it.
"""
import contextlib
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Iterator, List, Optional


class BudgetExceeded(RuntimeError):
    """Raised before a call that could take the run past its limit. The call is not made."""


class Paused(RuntimeError):
    """Time is up. Nothing was sent; with a reply cache, the same run can be started again and continues here."""


@dataclass(frozen=True)
class LLMCall:
    """Measured usage of one model call. `input_tokens` counts the whole prompt, cached or not."""
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    stop_reason: str = ""
    role: str = "unassigned"
    cost_usd: Optional[float] = None  # None: the model has no listed price
    cached: bool = False              # answered from our own reply cache, so nothing was sent
    replayed_usd: float = 0.0         # what a cached answer cost when it was first given
    prompt_cache_read: int = 0        # part of input_tokens that Bedrock re-read at a tenth of the price


@dataclass
class Budget:
    """
    Hard limits for a run. A call reserves its worst-case cost before it is sent and settles the
    real cost afterwards, so agents running at the same time cannot jointly overshoot.
    """
    max_usd: float = 0.10
    max_calls: int = 60
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reserve(self, worst_case_usd: float) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"call limit reached ({self.max_calls} model calls)")
            if self.spent_usd + self.reserved_usd + worst_case_usd > self.max_usd:
                raise BudgetExceeded(
                    f"the next call could cost ${worst_case_usd:.4f}; ${self.spent_usd:.4f} of "
                    f"${self.max_usd:.4f} is spent and ${self.reserved_usd:.4f} is reserved"
                )
            self.calls += 1
            self.reserved_usd += worst_case_usd

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reserved_usd)
            self.spent_usd += actual_usd

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self.max_usd - self.spent_usd - self.reserved_usd)


class RunContext:
    def __init__(self, run_id: str, budget: Optional[Budget] = None, resume_key: str = ""):
        """`resume_key` separates cached replies, so a second attempt at a task is a new attempt."""
        self.run_id = run_id
        self.resume_key = resume_key
        self.budget = budget or Budget()
        self._calls: List[LLMCall] = []
        self._lock = threading.Lock()

    def record(self, call: LLMCall) -> None:
        if call.role == "unassigned":
            call = replace(call, role=_role.get())
        with self._lock:
            self._calls.append(call)

    @property
    def calls(self) -> List[LLMCall]:
        with self._lock:
            return list(self._calls)


_adhoc = RunContext("adhoc")
_current: ContextVar[Optional[RunContext]] = ContextVar("run_context", default=None)
_role: ContextVar[str] = ContextVar("agent_role", default="unassigned")


def current() -> RunContext:
    """The active run, or a shared fallback with the default budget for calls made outside one."""
    return _current.get() or _adhoc


@contextlib.contextmanager
def run_scope(context: RunContext) -> Iterator[RunContext]:
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


@contextlib.contextmanager
def role_scope(role: str) -> Iterator[None]:
    token = _role.set(role)
    try:
        yield
    finally:
        _role.reset(token)
