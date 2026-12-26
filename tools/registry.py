# tools/registry.py
"""Role-checked tools. A failed tool returns {"error": ...}; it never returns failure text as output."""
import os
import re
import time
from typing import Any, Callable, Dict, Iterable

from ddgs import DDGS

from tools.policy import Effects, PolicyBlocked, check
from tools.sandbox import run_sandboxed


class ToolError(RuntimeError):
    """The tool ran but has no usable result."""


def run_python_code(code: str, timeout_seconds: float = 5) -> str:
    """Execute model-written Python in the isolated sandbox and return what it printed."""
    result = run_sandboxed(code, timeout_seconds)
    if not result.ok:
        printed = f"\nPrinted before the error:\n{result.output}" if result.output else ""
        raise ToolError(f"Execution Error: {result.error}{printed}")
    return result.output or "Code executed successfully with no stdout."


def web_search(query: str, max_results: int = 3) -> str:
    """Live web search. Raises ToolError when there is nothing to report."""
    try:
        results = list(DDGS().text(query, max_results=max_results))
    except Exception as exc:
        raise ToolError(f"Search Error: {exc}") from exc
    if not results:
        raise ToolError("Search Error: no web results found.")
    return "\n\n".join(
        f"Title: {r.get('title')}\nSnippet: {r.get('body')}\nURL: {r.get('href')}" for r in results
    )


_SECRET_NAME = re.compile(r"SECRET|TOKEN|PASSWORD|API_KEY|ACCESS_KEY", re.I)


def redact(text: str) -> str:
    """Remove the value of any secret-looking environment variable from text that leaves a tool."""
    for name, value in os.environ.items():
        if _SECRET_NAME.search(name) and len(value) >= 8:
            text = text.replace(value, f"[{name} removed]")
    return text


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, func: Callable, allowed_roles: list[str], effects: Effects):
        """`effects` is required: a tool nobody has classified cannot be registered."""
        self._tools[name] = {"func": func, "allowed_roles": allowed_roles, "effects": effects}

    def execute(self, tool_name: str, specialist: str, labels: Iterable[str] = (), person_allowed: bool = False,
                **kwargs) -> Dict[str, Any]:
        """
        Run a tool. `labels` says what the caller has read. The reply holds "output" or "error",
        "blocked" when the policy stopped it, and "labels" to add to the caller's own.
        """
        start = time.perf_counter()

        def finish(**fields) -> Dict[str, Any]:
            return {**fields, "duration": round(time.perf_counter() - start, 4)}

        tool = self._tools.get(tool_name)
        if tool is None:
            return finish(error=f"Tool '{tool_name}' not found.")
        if specialist not in tool["allowed_roles"]:
            return finish(error=f"Security violation: '{specialist}' cannot access tool '{tool_name}'.")
        try:
            if not person_allowed:
                check(tool_name, tool["effects"], labels)
            output = tool["func"](**kwargs)
        except PolicyBlocked as exc:
            return finish(error=str(exc), blocked=True)
        except Exception as exc:
            return finish(error=redact(str(exc)))
        return finish(output=redact(output) if isinstance(output, str) else output,
                      labels=sorted(tool["effects"].labels))


registry = ToolRegistry()
registry.register("run_python_code", run_python_code, allowed_roles=["coder"], effects=Effects())
registry.register("web_search", web_search, allowed_roles=["researcher"],
                  effects=Effects(reads_untrusted=True, sends_out=True))
