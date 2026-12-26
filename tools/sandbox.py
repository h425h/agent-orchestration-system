"""
Runs model-written Python in a separate, locked-down process.

The previous version called exec() inside the orchestrator with the real __import__, so generated
code could read the AWS keys in os.environ, and it only worked on the main thread.

Layers, outermost first:
  1. a new process with an EMPTY environment, an empty temporary directory and a hard kill on timeout
  2. operating-system limits on CPU time, memory, file size and open files
  3. an audit hook that refuses files, sockets, processes and foreign code
  4. a syntax check that only allows an allow-list of pure-computation modules

This stops careless and opportunistic code. It is not a boundary against a determined attacker who
has a CPython escape: for untrusted users, run it inside a container or microVM as well.
"""
import ast
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ALLOWED_MODULES = frozenset({
    "array", "bisect", "cmath", "collections", "copy", "csv", "dataclasses", "datetime", "decimal", "enum",
    "fractions", "functools", "heapq", "io", "itertools", "json", "math", "operator", "random", "re",
    "statistics", "string", "textwrap", "time", "tracemalloc", "typing",
})
BLOCKED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "help", "exit", "quit", "memoryview", "__import__", "__builtins__", "__loader__", "__spec__",
})
# Dunder attributes are the usual way out of a restricted namespace (().__class__.__subclasses__()).
ALLOWED_DUNDERS = frozenset({"__name__", "__init__", "__post_init__", "__len__", "__iter__", "__next__", "__doc__"})

MAX_OUTPUT_BYTES = 64_000
MEMORY_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    output: str
    error: str = ""


def check_source(code: str) -> str:
    """Return '' if the code may run, otherwise a message the model can act on."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or "."]
        for module in modules:
            if module.split(".")[0] not in ALLOWED_MODULES:
                return f"import of '{module}' is not allowed; use only {', '.join(sorted(ALLOWED_MODULES))}"
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"'{node.id}' is not available in the sandbox"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
            return f"attribute '{node.attr}' is not available in the sandbox"
    return ""


# Runs inside the child. It takes the limits first, then loads modules, then installs the hook.
_RUNNER = r"""
import builtins, sys
cpu, memory, output, modules = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
try:
    import resource
    for name, value in (("RLIMIT_CPU", cpu), ("RLIMIT_AS", memory), ("RLIMIT_FSIZE", output),
                        ("RLIMIT_NOFILE", 32), ("RLIMIT_CORE", 0)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError, AttributeError):
            pass  # macOS does not support every limit; the parent still enforces the timeout
except ImportError:
    pass
source = sys.stdin.read()
for name in modules:
    __import__(name)
import _strptime, linecache, traceback  # imported lazily by the standard library
# strptime() imports _strptime through the caller's __import__, so it has to be allowed here
allowed, real_import = frozenset(modules) | {"_strptime"}, builtins.__import__
libs = tuple(p for p in sys.path if p)

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in allowed:
        raise ImportError(f"import of '{name}' is not allowed")
    return real_import(name, globals, locals, fromlist, level)

BLOCK = ("socket.", "subprocess.", "ctypes.", "os.", "shutil.", "winreg.", "signal.", "pty.", "glob.", "tempfile.")

def hook(event, args):
    if event == "open":
        path, mode = args[0], args[1]
        if isinstance(path, str) and path.startswith(libs) and (mode is None or set(mode) <= set("rbt")):
            return
        raise PermissionError("file access is not allowed in the sandbox")
    if event.startswith(BLOCK) or event in ("sys._getframe.f_globals", "code.__new__", "gc.get_objects"):
        raise PermissionError(f"{event} is not allowed in the sandbox")

safe = {k: v for k, v in vars(builtins).items() if k not in set(sys.argv[5].split(","))}
safe["__import__"] = guarded_import
safe["__build_class__"] = builtins.__build_class__
program = compile(source, "<sandbox>", "exec")
sys.addaudithook(hook)
try:
    exec(program, {"__builtins__": safe, "__name__": "__main__"})
except SystemExit:
    pass
except BaseException as exc:
    sys.stdout.flush()
    line = next((f.lineno for f in reversed(traceback.extract_tb(exc.__traceback__)) if f.filename == "<sandbox>"), "?")
    print(f"{type(exc).__name__}: {exc} (line {line})", file=sys.stderr)
    sys.exit(1)
"""


def run_sandboxed(code: str, timeout_seconds: float = 5) -> SandboxResult:
    problem = check_source(code)
    if problem:
        return SandboxResult(False, "", problem)

    workdir = tempfile.mkdtemp(prefix="sandbox_")
    try:
        out_path, err_path = Path(workdir, "out"), Path(workdir, "err")
        empty = Path(workdir, "cwd")
        empty.mkdir()
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", _RUNNER,
                 str(int(timeout_seconds) + 1), str(MEMORY_BYTES), str(MAX_OUTPUT_BYTES),
                 ",".join(sorted(ALLOWED_MODULES)), ",".join(sorted(BLOCKED_NAMES))],
                stdin=subprocess.PIPE, stdout=out, stderr=err, env={}, cwd=empty, start_new_session=True,
            )
            try:
                process.communicate(code.encode(), timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return SandboxResult(False, _read(out_path), f"code exceeded the {timeout_seconds}s limit")
        output, error = _read(out_path), _read(err_path)
        if process.returncode != 0:
            return SandboxResult(False, output, error or f"process ended with status {process.returncode}")
        return SandboxResult(True, output + (f"\nSTDERR:\n{error}" if error else ""))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _read(path: Path) -> str:
    return path.read_bytes()[:MAX_OUTPUT_BYTES].decode("utf-8", "replace").strip()
