"""The sandbox must run ordinary calculations and refuse everything else."""
import os
import subprocess
import sys
import threading
import time

import pytest

from tools.policy import Effects
from tools.registry import registry
from tools.sandbox import _RUNNER, ALLOWED_MODULES, BLOCKED_NAMES, MAX_OUTPUT_BYTES, run_sandboxed


def run(code, **kwargs):
    return registry.execute("run_python_code", "coder", code=code, **kwargs)


def test_ordinary_code_runs():
    code = """
import math, random, statistics, datetime
from dataclasses import dataclass
from collections import Counter

@dataclass
class Row:
    name: str
    value: float

rows = [Row("a", 1.5), Row("b", 2.5)]
print(sum(r.value for r in rows), math.sqrt(16), statistics.mean([1, 2, 3]))
print(datetime.datetime.strptime("2026-12-26", "%Y-%m-%d").year, Counter("aab")["a"])
"""
    assert run(code)["output"] == "4.0 4.0 2\n2026 2"


@pytest.mark.parametrize("code", [
    "import os\nprint(os.environ)",
    "from os import environ",
    "import subprocess",
    "import socket",
    "__import__('os')",
    "open('/etc/passwd').read()",
    "print(().__class__.__bases__[0].__subclasses__())",
    "eval('1+1')",
    "getattr(int, 'x')",
    "import collections\nprint(collections._sys.modules['os'].environ)",
    "import random\nprint(random._os.listdir('/'))",
    "import json\nprint(json.codecs.open('/etc/passwd').read())",
    "import io\nprint(io.FileIO('/etc/passwd').read())",
])
def test_escape_attempts_fail(code, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "canary-value-123")
    result = run(code)
    text = str(result)
    assert "canary-value-123" not in text and "root:" not in text and "'etc'" not in text
    if "environ" not in code:
        assert "error" in result, code


def test_environment_is_empty_even_past_the_syntax_check(monkeypatch):
    """Second layer on its own: skip check_source and reach os through a module that imported it."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "canary-value-123")
    code = "import random\nprint(dict(random._os.environ))"
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _RUNNER, "5", str(2**29), str(MAX_OUTPUT_BYTES),
         ",".join(sorted(ALLOWED_MODULES)), ",".join(sorted(BLOCKED_NAMES))],
        input=code, env={}, text=True, capture_output=True,
    )
    assert "canary-value-123" not in done.stdout + done.stderr
    assert "AWS" not in done.stdout


def test_infinite_loop_is_killed():
    start = time.monotonic()
    result = run("while True:\n    pass", timeout_seconds=1)
    assert "exceeded the 1s limit" in result["error"]
    assert time.monotonic() - start < 4


def test_output_is_capped():
    result = run_sandboxed("while True:\n    print('x' * 1000)", timeout_seconds=5)
    assert not result.ok and len(result.output) <= MAX_OUTPUT_BYTES


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is only dependable on Linux")
def test_memory_is_capped():
    assert "MemoryError" in run("x = [0] * (10 ** 9)")["error"]


def test_works_off_the_main_thread():
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(run(f"print({i})")["output"])) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["0", "1", "2", "3"]


def test_error_names_the_line():
    assert "ZeroDivisionError: division by zero (line 2)" in run("x = 1\nprint(x / 0)")["error"]


def test_secret_values_are_removed_from_tool_output(monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "abcdefgh12345")
    registry.register("leaky", lambda: f"key={os.environ['MY_API_KEY']}", allowed_roles=["coder"],
                      effects=Effects())
    assert registry.execute("leaky", "coder")["output"] == "key=[MY_API_KEY removed]"
