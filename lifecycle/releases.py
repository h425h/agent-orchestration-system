"""
Immutable releases of the support agent.

A release records everything that shapes behaviour: instructions, model, guards on or off, the code and the
documents. Its id is a hash of that content, so a release cannot be edited, only replaced, and any
conversation can be traced to the exact version that held it.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from agents.bedrock_llm import BedrockLLM
from rag.chunking import Document
from support.agent import INSTRUCTIONS, SupportAgent
from support.knowledge import Knowledge
from support.specialists import Comparer

ROOT = Path(__file__).resolve().parent.parent
CODE = ("support/agent.py", "support/guards.py", "support/knowledge.py", "support/specialists.py", "rag/index.py", "rag/chunking.py", "rag/tokens.py")


class ReleaseError(RuntimeError):
    """The release cannot be trusted or cannot run here."""


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def code_hash() -> str:
    return _hash("\n".join((ROOT / name).read_text(encoding="utf-8") for name in CODE))


def knowledge_hash(documents: Iterable[Document]) -> str:
    return _hash("\n".join(sorted(f"{d.doc_id}|{d.title}|{d.text}|{sorted(d.metadata.items())}" for d in documents)))


@dataclass(frozen=True)
class Release:
    model_id: str
    instructions: str
    guards: bool
    code: str
    knowledge: str

    @property
    def release_id(self) -> str:
        return _hash(json.dumps(asdict(self), sort_keys=True))


def current(model_id: str, documents: Iterable[Document], guards: bool = True) -> Release:
    return Release(model_id, INSTRUCTIONS, guards, code_hash(), knowledge_hash(documents))


class Registry:
    """Releases as files, plus an append-only log of which one was live. Rolling back is one more log line."""

    def __init__(self, folder: str | Path = "releases"):
        self.folder = Path(folder)

    def save(self, release: Release, note: str) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{release.release_id}.json"
        if not path.exists():
            path.write_text(json.dumps({"note": note, "content": asdict(release)}, indent=2), encoding="utf-8")
        return release.release_id

    def load(self, release_id: str) -> Release:
        path = self.folder / f"{release_id}.json"
        if not path.exists():
            raise ReleaseError(f"no release {release_id}")
        release = Release(**json.loads(path.read_text(encoding="utf-8"))["content"])
        if release.release_id != release_id:
            raise ReleaseError(f"release {release_id} was edited after it was saved")
        return release

    def activate(self, release_id: str) -> None:
        self.load(release_id)
        with (self.folder / "live.log").open("a", encoding="utf-8") as log:
            log.write(release_id + "\n")

    def history(self) -> List[str]:
        path = self.folder / "live.log"
        return path.read_text(encoding="utf-8").split() if path.exists() else []

    def live(self) -> Optional[str]:
        return next(reversed(self.history()), None)

    def rollback(self) -> str:
        """Go back to the release that was live before the current one."""
        history = self.history()
        earlier = [r for r in history if r != history[-1]] if history else []
        if not earlier:
            raise ReleaseError("there is no earlier release to return to")
        self.activate(earlier[-1])
        return earlier[-1]


def build(release: Release, model, tools: list, policy: str, documents: List[Document]) -> SupportAgent:
    """An agent that behaves exactly as released, or an error saying what differs."""
    if release.code != code_hash():
        raise ReleaseError("this release was made with different code; check out the commit it was made from")
    if release.knowledge != knowledge_hash(documents):
        raise ReleaseError("the policy documents have changed since this release; test and release again")
    if model.model_id != release.model_id:
        raise ReleaseError(f"this release uses {release.model_id}, not {model.model_id}")
    knowledge = Knowledge(documents)
    return SupportAgent(model, tools, policy, knowledge, release.guards, release.instructions,
                        Comparer(BedrockLLM(release.model_id, thinking=True), knowledge))
