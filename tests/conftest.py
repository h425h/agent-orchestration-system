"""
Test bootstrap. Runs before any project module is imported, so the module-level
singletons (Bedrock clients, ChromaDB store) are created in an offline-safe, isolated way.
"""
import os
import tempfile

os.environ["ORCHESTRATOR_IGNORE_ENV_FILE"] = "1"
os.environ["AWS_REGION"] = "us-east-1"
# Overwrite, not setdefault: a developer's real keys must never reach the test suite.
os.environ["AWS_ACCESS_KEY_ID"] = "test"
os.environ["AWS_SECRET_ACCESS_KEY"] = "test"
os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
os.environ.pop("LLM_CACHE", None)

# Singletons create orchestrator_chroma/ and *.db files relative to the cwd.
os.chdir(tempfile.mkdtemp(prefix="orchestrator_tests_"))

import socket

import pytest

_real_connect = socket.socket.connect


def _offline_connect(self, address):
    """The suite must pass with no network. Only local sockets are allowed."""
    if self.family == getattr(socket, "AF_UNIX", None):
        return _real_connect(self, address)
    if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost"):
        return _real_connect(self, address)
    raise RuntimeError(f"test tried to open a network connection to {address!r}")


socket.socket.connect = _offline_connect


@pytest.fixture(autouse=True)
def _clean_shared_state():
    from agents.approval_queue import approval_queue
    from eval.tracer import tracer
    approval_queue.clear()
    tracer.clear()
    yield
    approval_queue.clear()
