# eval/tracer.py
"""
Spans for every node and model call.

Each span goes to two places: an in-memory list for the dashboard, and OpenTelemetry, using its
`gen_ai.*` attribute names. Set OTEL_EXPORTER_OTLP_ENDPOINT to send them to any OTLP backend. Prompts
and replies are not recorded, because they can hold private text.
"""
import contextlib
import os
import threading
import time
import uuid
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional

from opentelemetry import trace
from pydantic import BaseModel, Field

_parent: ContextVar[Optional[str]] = ContextVar("parent_span", default=None)


class SpanRecord(BaseModel):
    span_id: str = Field(default_factory=lambda: f"span_{uuid.uuid4().hex[:8]}")
    parent_span_id: Optional[str] = None
    name: str
    agent_role: Optional[str] = None
    status: str = "running"  # running, success, error, paused
    start_time: float = Field(default_factory=time.time)
    end_time: Optional[float] = None
    latency_ms: Optional[float] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


def configure_export() -> bool:
    """Send spans to an OTLP endpoint when one is configured. Returns whether it did."""
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "agent-orchestration-system"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


class OrchestrationTracer:
    def __init__(self):
        self._spans: Dict[str, List[SpanRecord]] = {}
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def span(self, trace_id: str, name: str, agent_role: Optional[str] = None,
             attributes: Optional[Dict[str, Any]] = None) -> Iterator[SpanRecord]:
        """Time a block. The parent is the enclosing span, also across LangGraph's worker threads."""
        record = SpanRecord(name=name, agent_role=agent_role, parent_span_id=_parent.get(), attributes=dict(attributes or {}))
        with self._lock:
            self._spans.setdefault(trace_id, []).append(record)
        token = _parent.set(record.span_id)
        with trace.get_tracer("agent-orchestration-system").start_as_current_span(
                name, record_exception=False, set_status_on_exception=False) as exported:
            exported.set_attribute("gen_ai.conversation.id", trace_id)
            if agent_role:
                exported.set_attribute("gen_ai.agent.name", agent_role)
            try:
                yield record
                record.status = "success"
            except BaseException as exc:
                if type(exc).__name__ == "GraphInterrupt":  # waiting for a person is not a failure
                    record.status = "paused"
                else:
                    record.status, record.error = "error", f"{type(exc).__name__}: {exc}"[:500]
                    exported.set_status(trace.StatusCode.ERROR, type(exc).__name__)
                raise
            finally:
                _parent.reset(token)
                record.end_time = time.time()
                record.latency_ms = round((record.end_time - record.start_time) * 1000, 2)
                for key, value in record.attributes.items():
                    if isinstance(value, (str, int, float, bool)):
                        exported.set_attribute(key, value)

    def trace_ids(self) -> List[str]:
        with self._lock:
            return list(self._spans)

    def get_trace_tree(self, trace_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [span.model_dump() for span in self._spans.get(trace_id, [])]

    def clear(self):
        with self._lock:
            self._spans.clear()


tracer = OrchestrationTracer()
