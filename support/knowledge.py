"""The policy documents: search by passage, read whole documents, and see what exists."""
from typing import Dict, Iterable, List

from rag.chunking import Document
from rag.index import Index

MAX_TOPIC_DOCUMENTS = 14  # the most the agent may read in one go


class Knowledge:
    """
    A procedure is only safe to follow when all of it is visible: a passage that says "close the
    account" without the eligibility rules above it does harm. So passages are matched, and the
    documents they came from are returned.
    """

    def __init__(self, documents: Iterable[Document], **index_options):
        self.documents = {d.doc_id: d for d in documents}
        self.index = Index.from_documents(self.documents.values(), **index_options)

    def search(self, query: str, k: int = 6, mode: str = "hybrid", topic: str = "") -> List[Document]:
        found: List[str] = []
        where = {"topic": topic} if topic in self.topics() else None
        for hit in self.index.search(query, k=k * 6, mode=mode, where=where):
            if hit.chunk.doc_id not in found:
                found.append(hit.chunk.doc_id)
        return [self.documents[doc_id] for doc_id in found[:k]]

    def topics(self) -> Dict[str, List[Document]]:
        grouped: Dict[str, List[Document]] = {}
        for document in self.documents.values():
            if topic := document.metadata.get("topic"):
                grouped.setdefault(topic, []).append(document)
        return dict(sorted(grouped.items()))

    def contents(self) -> str:
        """
        A table of contents for the prompt. Search finds what the agent asks for; this shows what exists,
        so it can compare every product and knows which procedures it is able to carry out.
        """
        lines = []
        for topic, documents in self.topics().items():
            lines.append(f"{topic} ({len(documents)})")
            if len(documents) > MAX_TOPIC_DOCUMENTS:  # too big to read at once, so show what is inside
                lines += [f"  - {d.title}" for d in documents]
        procedures = sorted(d.title for d in self.documents.values() if d.metadata.get("kind") == "procedure"
                            and len(self.topics().get(d.metadata.get("topic"), [])) <= MAX_TOPIC_DOCUMENTS)
        parts = ["Topics, with their number of documents:\n" + "\n".join(lines)] if lines else []
        if procedures:
            parts.append("Internal documents on other topics:\n" + "\n".join(procedures))
        return "\n\n".join(parts)
