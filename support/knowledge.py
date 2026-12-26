"""Search the policy documents by passage, but hand the agent whole documents."""
from typing import Iterable, List

from rag.chunking import Document
from rag.index import Index


class Knowledge:
    """
    A procedure is only safe to follow when all of it is visible: a passage that says "close the
    account" without the eligibility rules above it does harm. So passages are matched, and the
    documents they came from are returned.
    """

    def __init__(self, documents: Iterable[Document], **index_options):
        self.documents = {d.doc_id: d for d in documents}
        self.index = Index.from_documents(self.documents.values(), **index_options)

    def search(self, query: str, k: int = 6, mode: str = "hybrid") -> List[Document]:
        found: List[str] = []
        for hit in self.index.search(query, k=k * 6, mode=mode):
            if hit.chunk.doc_id not in found:
                found.append(hit.chunk.doc_id)
        return [self.documents[doc_id] for doc_id in found[:k]]
