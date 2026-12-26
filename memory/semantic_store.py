# memory/semantic_store.py
"""
Long-term memory: which plan worked for which kind of task.

Only the user's own request and the plan are stored. The plan is written before any web page or
document is read, so nothing an outsider wrote, and nothing private from a document, can be saved in
one run and resurface in another. (An earlier version saved a summary of each run's output.)
"""
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, List

import chromadb

from rag.embeddings import StaticEmbedder

# A nearest neighbour always exists, even when nothing is related. Below this similarity it is noise.
MIN_SIMILARITY = 0.45


logger = logging.getLogger(__name__)


class _Embedding(chromadb.EmbeddingFunction):
    """The project's offline embedder. Chroma's default downloads an 80 MB model on first use."""

    def __init__(self):
        self._embedder = StaticEmbedder()

    def __call__(self, input):
        return list(self._embedder.embed(list(input)))

    @staticmethod
    def name() -> str:
        return "wordllama-static"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "_Embedding":
        return _Embedding()


class SemanticMemoryStore:
    def __init__(self, persist_directory: str = "orchestrator_chroma"):
        self._directory = os.path.abspath(persist_directory)  # stays right if the working directory changes
        self._opened = None

    @property
    def collection(self):
        if self._opened is None:
            client = chromadb.PersistentClient(path=self._directory)
            self._opened = client.get_or_create_collection(
                name="plans", embedding_function=_Embedding(), metadata={"hnsw:space": "cosine"})
        return self._opened

    def remember_run(self, state: Dict[str, Any], user_id: str = "default_user") -> str:
        """Save a completed run's task and plan."""
        results = state["results"]
        steps = [{"specialist": t["specialist"], "description": t["description"], "dependencies": t["dependencies"],
                  "attempts": results.get(t["id"], {}).get("attempts", 0)} for t in state["plan"]["subtasks"]]
        return self._add(state["task"], json.dumps(steps), user_id)

    def store_memory(self, task: str, approach: str, user_id: str = "default_user") -> str:
        """Save a lesson that a person wrote."""
        return self._add(task, approach, user_id)

    def try_recall(self, query: str, limit: int = 2) -> List[Dict[str, Any]]:
        """Recall for the planner. Memory only helps with planning, so a broken store must not stop a run."""
        try:
            return self.recall_similar_memories(query, limit=limit)
        except Exception as exc:
            logger.warning("Long-term memory is unavailable, planning without it: %s", str(exc)[:200])
            return []

    def try_remember(self, state: Dict[str, Any]) -> bool:
        """Save a finished run. The answer already exists, so a failure here is only logged."""
        try:
            self.remember_run(state)
            return True
        except Exception as exc:
            logger.warning("The run finished, but it could not be saved to memory: %s", str(exc)[:200])
            return False

    def _add(self, task: str, approach: str, user_id: str) -> str:
        memory_id, now = f"mem_{uuid.uuid4().hex[:8]}", time.time()
        self.collection.add(ids=[memory_id], documents=[task[:2000]], metadatas=[{
            "user_id": user_id, "approach": approach[:4000], "uses": 0, "created_at": now, "last_used_at": now}])
        return memory_id

    def recall_similar_memories(self, query: str, user_id: str = "default_user", limit: int = 3) -> List[Dict[str, Any]]:
        """Similar past tasks of this user, best first. Returns nothing when none is close enough."""
        found = self.collection.query(query_texts=[query], n_results=limit, where={"user_id": user_id})
        memories = []
        for memory_id, task, info, distance in zip(found["ids"][0], found["documents"][0], found["metadatas"][0],
                                                   found["distances"][0], strict=True):
            if 1 - distance < MIN_SIMILARITY:
                continue
            info = {**info, "uses": info["uses"] + 1, "last_used_at": time.time()}
            self.collection.update(ids=[memory_id], metadatas=[info])
            memories.append({"id": memory_id, "similarity": round(1 - distance, 3), "metadata": info,
                             "content": f"Task: {task}\nPlan that worked: {info['approach']}"})
        return memories

    def expire_stale_memories(self, max_age_seconds: float = 90 * 86400, min_uses: int = 2) -> int:
        """Delete memories that are old and were rarely useful."""
        records, now = self.collection.get(), time.time()
        stale = [i for i, info in zip(records["ids"], records["metadatas"], strict=True)
                 if now - info["last_used_at"] > max_age_seconds and info["uses"] < min_uses]
        if stale:
            self.collection.delete(ids=stale)
        return len(stale)

    def get_memory_dashboard(self, user_id: str = "default_user") -> List[Dict[str, Any]]:
        records = self.collection.get(where={"user_id": user_id})
        return [{"id": i, "document": d, "metadata": m}
                for i, d, m in zip(records["ids"], records["documents"], records["metadatas"], strict=True)]

    def delete_user_memories(self, user_id: str) -> int:
        """Delete everything stored for a user."""
        count = len(self.collection.get(where={"user_id": user_id})["ids"])
        if count:
            self.collection.delete(where={"user_id": user_id})
        return count


semantic_memory = SemanticMemoryStore()
