"""
A folder of documents that agents can search.

Optional `workspace.json` in the folder describes the files:
    {"documents": {"board-pack-v2.md": {"title": "Board pack", "date": "2026-06-30",
                                        "supersedes": "board-pack-v1.md"}}}
A superseded document stays searchable on request, but is left out by default.
"""
import functools
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from rag.chunking import Document
from rag.embeddings import Embedder, StaticEmbedder
from rag.index import Hit, Index

TEXT_TYPES = {".md", ".txt", ".rst", ".csv"}
CURRENT, SUPERSEDED = "current", "superseded"


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        if not any(text.strip() for text in pages):
            raise ValueError(f"{path.name} has no text layer. Scanned PDFs need OCR first.")
        return "\n\n".join(f"# Page {number}\n\n{text}" for number, text in enumerate(pages, 1))
    return path.read_text(encoding="utf-8", errors="replace")


def load_documents(folder: Path) -> List[Document]:
    described: Dict[str, dict] = {}
    if (folder / "workspace.json").exists():
        described = json.loads((folder / "workspace.json").read_text(encoding="utf-8")).get("documents", {})
    replaced = {info["supersedes"] for info in described.values() if info.get("supersedes")}
    documents = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if path.suffix.lower() not in TEXT_TYPES | {".pdf"} or any(part.startswith(".") for part in Path(name).parts):
            continue
        info = described.get(name, {})
        documents.append(Document(name, info.get("title") or path.stem.replace("-", " ").replace("_", " "), read_file(path), {
            "date": info.get("date", ""), "status": SUPERSEDED if name in replaced else CURRENT}))
    if not documents:
        raise ValueError(f"No readable documents in {folder}. Supported: {', '.join(sorted(TEXT_TYPES))}, .pdf")
    return documents


class Workspace:
    def __init__(self, documents: List[Document], embedder: Optional[Embedder] = None):
        self.documents = documents
        self.index = Index.from_documents(documents, embedder=embedder or StaticEmbedder())

    def search(self, queries: List[str], k: int = 6, include_superseded: bool = False) -> List[Hit]:
        where = None if include_superseded else {"status": CURRENT}
        return self.index.search_many(queries, k=k, where=where)


def open_workspace(folder: str) -> Workspace:
    """Load a folder. The index is rebuilt only when a file changes."""
    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{folder} is not a folder")
    stamp = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        stat = item.stat()
        stamp.update(f"{item}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return _open(str(path), stamp.hexdigest())


@functools.lru_cache(maxsize=4)
def _open(path: str, stamp: str) -> Workspace:
    return Workspace(load_documents(Path(path)))
