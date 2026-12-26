"""
A lifetime spending cap that survives restarts.

Budget limits one run. This ledger limits the project: every real Bedrock call is appended to a
small SQLite file, and no call starts once the total could pass BEDROCK_TOTAL_USD_CAP.
"""
import os
import sqlite3
import threading
import time
from pathlib import Path


class LifetimeCapReached(RuntimeError):
    """All spending is stopped until the cap is raised on purpose."""


class SpendLedger:
    def __init__(self, path: str | Path = "bedrock_spend.db", cap_usd: float | None = None):
        self.cap_usd = float(os.getenv("BEDROCK_TOTAL_USD_CAP", "2.00")) if cap_usd is None else cap_usd
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=30, isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS spend (id INTEGER PRIMARY KEY, at REAL, run_id TEXT, model TEXT, usd REAL)"
        )
        self._lock = threading.Lock()

    def total(self) -> float:
        with self._lock:
            return self._db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()[0]

    def reserve(self, run_id: str, model: str, worst_case_usd: float) -> int:
        """Book the worst case. BEGIN IMMEDIATE makes this safe across processes too."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                total = self._db.execute("SELECT COALESCE(SUM(usd), 0) FROM spend").fetchone()[0]
                if total + worst_case_usd > self.cap_usd:
                    raise LifetimeCapReached(
                        f"${total:.4f} of the ${self.cap_usd:.2f} project cap is used. "
                        "Raise BEDROCK_TOTAL_USD_CAP in .env to continue."
                    )
                row = self._db.execute(
                    "INSERT INTO spend (at, run_id, model, usd) VALUES (?, ?, ?, ?)",
                    (time.time(), run_id, model, worst_case_usd),
                ).lastrowid
                self._db.execute("COMMIT")
                return row
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def settle(self, row: int, actual_usd: float) -> None:
        with self._lock:
            self._db.execute("UPDATE spend SET usd = ? WHERE id = ?", (actual_usd, row))
