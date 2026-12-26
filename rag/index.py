"""
Hybrid search over passages: BM25 for exact terms, vectors for meaning, fused by rank.

Vectors are compared exactly with numpy. That is simpler than an approximate index and fast enough
up to roughly a hundred thousand passages; past that, put the same interface over a vector database.
"""
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from rag.chunking import Chunk, Document, chunk_by_structure
from rag.embeddings import Embedder, StaticEmbedder
from rag.tokens import tokens

K1, B, RRF_K = 1.5, 0.75, 60


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    # How much of the question's distinctive vocabulary the passage contains, 0 to 1.
    coverage: float


class Index:
    def __init__(self, chunks: Iterable[Chunk], embedder: Optional[Embedder] = None,
                 tokenize: Callable[[str], List[str]] = tokens, with_header: bool = True,
                 vectors: Optional[np.ndarray] = None):
        # Identical passages (boilerplate, repeated sections) would crowd out other results.
        unique: Dict[tuple, Chunk] = {}
        for chunk in chunks:
            key = (" ".join(chunk.text.split()), tuple(sorted(chunk.metadata.items())))
            unique.setdefault(key, chunk)
        self.chunks = list(unique.values())
        self.embedder = embedder or StaticEmbedder()
        self._tokenize = tokenize
        texts = [c.index_text if with_header else c.text for c in self.chunks]

        self._postings: Dict[str, List[tuple]] = defaultdict(list)
        lengths = []
        for row, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self._postings[term].append((row, count))
        self._lengths = np.array(lengths, dtype=np.float32)
        self._average = float(self._lengths.mean()) if lengths else 1.0
        self.vectors = self.embedder.embed(texts) if vectors is None else vectors
        if len(self.vectors) != len(self.chunks):
            raise ValueError("vector count does not match passage count; rebuild the index")

    @classmethod
    def from_documents(cls, documents: Iterable[Document], **options) -> "Index":
        return cls([chunk for document in documents for chunk in chunk_by_structure(document)], **options)

    def idf(self, term: str) -> float:
        seen = len(self._postings.get(term, ()))
        return math.log(1 + (len(self.chunks) - seen + 0.5) / (seen + 0.5))

    def keyword_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for term in set(self._tokenize(query)):
            weight = self.idf(term)
            for row, count in self._postings.get(term, ()):
                norm = K1 * (1 - B + B * self._lengths[row] / self._average)
                scores[row] += weight * count * (K1 + 1) / (count + norm)
        return scores

    def vector_scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.embedder.embed([query])[0] if self.chunks else np.zeros(0)

    def coverage(self, query: str, row: int) -> float:
        terms = set(self._tokenize(query))
        total = sum(self.idf(t) for t in terms)
        present = sum(self.idf(t) for t in terms if any(r == row for r, _ in self._postings.get(t, ())))
        return present / total if total else 0.0

    def search(self, query: str, k: int = 8, mode: str = "hybrid", where: Optional[Dict[str, object]] = None,
               candidates: int = 50) -> List[Hit]:
        """
        `query` is one search. `search_many` takes several phrasings of the same question.

        `where` keeps passages whose metadata matches, e.g. {"workspace": "acme", "status": "current"}.
        It is applied before ranking, so another workspace's text can never reach a prompt.
        """
        return self.search_many([query], k, mode, where, candidates)

    def search_many(self, queries: Sequence[str], k: int = 8, mode: str = "hybrid",
                    where: Optional[Dict[str, object]] = None, candidates: int = 50) -> List[Hit]:
        """Fuse the results of several phrasings, so an agent can search in the document's own words."""
        queries = [q for q in queries if q.strip()]
        allowed = [row for row, chunk in enumerate(self.chunks) if _matches(chunk.metadata, where)]
        if not allowed or not queries:
            return []
        if mode not in ("keyword", "vector", "hybrid"):
            raise ValueError(f"unknown search mode: {mode}")
        rankings = []
        for query in queries:
            rankings += self._rank(query, allowed, mode, candidates)

        fused: Dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for position, row in enumerate(ranking, start=1):
                fused[row] += 1 / (RRF_K + position)
        order = sorted(fused, key=lambda r: (-fused[r], r))[:k]
        return [Hit(self.chunks[r], fused[r], max(self.coverage(q, r) for q in queries)) for r in order]

    def _rank(self, query: str, allowed: List[int], mode: str, candidates: int) -> List[List[int]]:
        rankings = []
        if mode in ("keyword", "hybrid"):
            scores = self.keyword_scores(query)
            rankings.append([r for r in sorted(allowed, key=lambda r: -scores[r]) if scores[r] > 0][:candidates])
        if mode in ("vector", "hybrid"):
            scores = self.vector_scores(query)
            rankings.append(sorted(allowed, key=lambda r: -scores[r])[:candidates])
        return rankings

    def save(self, folder: str | Path) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.jsonl").write_text(
            "\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in self.chunks), encoding="utf-8")
        np.save(path / "vectors.npy", self.vectors)
        (path / "manifest.json").write_text(json.dumps({"embedder": self.embedder.name, "chunks": len(self.chunks)}))

    @classmethod
    def load(cls, folder: str | Path, embedder: Optional[Embedder] = None) -> "Index":
        path = Path(folder)
        embedder = embedder or StaticEmbedder()
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["embedder"] != embedder.name:
            raise ValueError(f"index was built with {manifest['embedder']}, not {embedder.name}; rebuild it")
        lines = (path / "chunks.jsonl").read_text(encoding="utf-8").split("\n")
        chunks = [Chunk(**json.loads(line)) for line in lines if line]
        return cls(chunks, embedder=embedder, vectors=np.load(path / "vectors.npy"))


def _matches(metadata: Dict[str, str], where: Optional[Dict[str, object]]) -> bool:
    for key, wanted in (where or {}).items():
        value = metadata.get(key)
        if value not in wanted if isinstance(wanted, (list, set, tuple)) else value != wanted:
            return False
    return True
