"""
Serves the review screen on this computer and saves the tests a reviewer writes.

The browser sends only its decision: which conversation, which message, what should have happened. The test is rebuilt
here from the recording, by the same code that made the others, and is refused if it would miss its own mistake.
"""
import json
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

from lifecycle import cases

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "review" / "dist"
MAX_BYTES = 20_000


def save_test(request: Dict[str, Any], site: Path, folder: Path) -> Tuple[int, Dict[str, str]]:
    """(HTTP status, answer)"""
    number, case_id, at = str(request.get("conversation")), str(request.get("case_id")), request.get("at")
    if not re.fullmatch(r"\d{3}", number) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", case_id) or len(case_id) > 60:
        return 400, {"error": "The conversation or the test name is not valid."}
    recording = site / "data" / "conversations" / f"{number}.json"
    if not recording.exists():
        return 404, {"error": "That conversation is not here."}
    if (folder / f"{case_id}.json").exists():
        return 409, {"error": "The project already has a test with this name. Choose another."}
    given = request.get("expect")
    keys = ("calls", "never_calls", "says", "never_says")
    if not isinstance(given, dict) or not all(isinstance(given.get(k), list) and all(isinstance(v, str) for v in given[k]) for k in keys):
        return 400, {"error": "What should have happened is missing."}
    row = json.loads(recording.read_text(encoding="utf-8"))
    if row["agent"] != "ours":
        return 400, {"error": "Tests can only be made from our agent's conversations."}
    if not isinstance(at, int) or not 0 <= at < len(row["messages"]):
        return 400, {"error": "The marked message is not in this conversation."}
    try:
        case = cases.from_recording(row, at, case_id, str(request.get("why", "")).strip()[:1000], cases.Expectation(**{k: given[k] for k in keys}))
    except (ValueError, re.error) as problem:
        return 422, {"error": f"Not saved: {problem}."}
    path = case.save(folder)
    return 201, {"path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, folder: Path, **kwargs: Any):
        self.folder = folder
        super().__init__(*args, **kwargs)

    def _answer(self, status: int, body: Dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _is_ours(self) -> bool:
        """Another website open in the same browser must not be able to write files here."""
        host = self.headers.get("Host", "")
        return host.split(":")[0] in ("127.0.0.1", "localhost") and self.headers.get("Origin") in (None, f"http://{host}")

    def do_GET(self) -> None:
        if self.path == "/api/health":
            return self._answer(200, {"saves": True})
        super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/api/tests" or not self._is_ours() or self.headers.get_content_type() != "application/json" or length > MAX_BYTES:
            return self._answer(403, {"error": "Not allowed."})
        try:
            request = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return self._answer(400, {"error": "The request is not valid."})
        self._answer(*save_test(request if isinstance(request, dict) else {}, Path(self.directory), self.folder))

    def log_message(self, *_: Any) -> None:
        """Quiet: the reviewer is looking at the browser."""


def server(port: int = 8765, site: Path = SITE, folder: Path = cases.FOLDER) -> ThreadingHTTPServer:
    if not (site / "index.html").exists():
        raise FileNotFoundError("Build the screen first: cd review && npm ci && npm run build")
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(site), folder=folder))
