# agents/approval_queue.py
"""
Tickets for decisions that need a person, stored in SQLite so they survive a restart and can be
answered from another process (the CLI, the web UI) hours later.
"""
import datetime
import hashlib
import os
import sqlite3
import threading
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from agents.escalation import ApprovalLevel, EscalationReason


class ReviewDecision(str, Enum):
    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    TAKEN_OVER = "taken_over"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class ReviewQueueItem(BaseModel):
    """A paused decision, with everything a reviewer needs to make it."""
    ticket_id: str
    thread_id: str = Field(description="LangGraph persistent thread identifier")
    created_at: str = Field(default_factory=_now)
    status: str = Field(default="pending", description="pending, resolved")
    level: ApprovalLevel
    reason: EscalationReason
    description: str
    context: Dict[str, Any] = Field(default_factory=dict)
    decision: Optional[ReviewDecision] = None
    human_feedback: Optional[str] = None
    modified_output: Optional[str] = None
    modified_plan: Optional[Dict[str, Any]] = None
    resolved_at: Optional[str] = None


class ApprovalQueue:
    def __init__(self, path: Optional[str] = None):
        self._path = path or os.getenv("APPROVALS_DB", "approvals.db")
        self._lock = threading.Lock()
        self._connection: Optional[sqlite3.Connection] = None

    @property
    def _db(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._path, check_same_thread=False, isolation_level=None, timeout=30)
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS tickets (ticket_id TEXT PRIMARY KEY, status TEXT, created_at TEXT, item TEXT)"
            )
        return self._connection

    def enqueue(self, thread_id: str, level: ApprovalLevel, reason: EscalationReason, description: str,
                context: Dict[str, Any], key: str = "") -> ReviewQueueItem:
        """
        Register a ticket. LangGraph re-runs a paused node from its first line when it resumes, so the
        id is derived from the thread and `key`: asking the same question again returns the same ticket.
        """
        ticket_id = "rev_" + hashlib.sha256(f"{thread_id}\0{key or description}".encode()).hexdigest()[:12]
        item = ReviewQueueItem(ticket_id=ticket_id, thread_id=thread_id, level=level, reason=reason,
                               description=description, context=context)
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO tickets VALUES (?, 'pending', ?, ?)",
                             (ticket_id, item.created_at, item.model_dump_json()))
        return self.get_ticket(ticket_id)

    def get_pending_tickets(self, thread_id: Optional[str] = None) -> List[ReviewQueueItem]:
        with self._lock:
            rows = self._db.execute("SELECT item FROM tickets WHERE status = 'pending' ORDER BY created_at").fetchall()
        items = [ReviewQueueItem.model_validate_json(row[0]) for row in rows]
        return [i for i in items if thread_id in (None, i.thread_id)]

    def get_ticket(self, ticket_id: str) -> Optional[ReviewQueueItem]:
        with self._lock:
            row = self._db.execute("SELECT item FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return ReviewQueueItem.model_validate_json(row[0]) if row else None

    def resolve_ticket(self, ticket_id: str, decision: ReviewDecision, feedback: Optional[str] = None,
                       modified_output: Optional[str] = None,
                       modified_plan: Optional[Dict[str, Any]] = None) -> ReviewQueueItem:
        """Record a decision once. A second answer to the same ticket is refused, not silently applied."""
        ticket = self.get_ticket(ticket_id)
        if ticket is None:
            raise KeyError(f"Ticket {ticket_id} not found in approval queue.")
        done = ticket.model_copy(update={
            "status": "resolved", "decision": decision, "human_feedback": feedback,
            "modified_output": modified_output, "modified_plan": modified_plan, "resolved_at": _now(),
        })
        with self._lock:
            changed = self._db.execute(
                "UPDATE tickets SET status = 'resolved', item = ? WHERE ticket_id = ? AND status = 'pending'",
                (done.model_dump_json(), ticket_id)).rowcount
        if not changed:
            raise ValueError(f"Ticket {ticket_id} was already resolved.")
        return done

    def clear(self):
        """Delete every ticket. For tests."""
        with self._lock:
            self._db.execute("DELETE FROM tickets")


approval_queue = ApprovalQueue()
