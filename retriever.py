"""
Scored Chroma retrieval helpers for the telecom RAG chatbot.
"""
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = str(BASE_DIR / "chroma_store")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _with_score(doc: Document, score: float) -> Document:
    metadata = dict(doc.metadata)
    metadata["score"] = float(score)
    return Document(page_content=doc.page_content, metadata=metadata)


def _dedupe_key(doc: Document) -> tuple[str, ...]:
    source = str(doc.metadata.get("source", "unknown"))
    if source == "faq":
        return (source, str(doc.metadata.get("faq_id", "")))
    if source == "ticket":
        return (source, str(doc.metadata.get("ticket_id", "")))
    if source == "guide":
        return (
            source,
            str(doc.metadata.get("page", "")),
            str(doc.metadata.get("chunk_index", "")),
            doc.page_content[:80],
        )
    return (source, doc.page_content[:80])


def _dedupe_docs(docs: list[Document], limit: int) -> list[Document]:
    seen = set()
    unique_docs = []
    for doc in docs:
        key = _dedupe_key(doc)
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
        if len(unique_docs) == limit:
            break
    return unique_docs


class TelecomRetriever:
    """Runs scored similarity search across the telecom Chroma collections."""

    def __init__(self) -> None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        self.stores = {
            "faq": Chroma(
                collection_name="faq",
                embedding_function=embeddings,
                persist_directory=CHROMA_DIR,
            ),
            "tickets": Chroma(
                collection_name="tickets",
                embedding_function=embeddings,
                persist_directory=CHROMA_DIR,
            ),
            "guides": Chroma(
                collection_name="guides",
                embedding_function=embeddings,
                persist_directory=CHROMA_DIR,
            ),
        }

    def search_collection(self, collection_name: str, query: str, k: int = 3) -> list[Document]:
        results = self.stores[collection_name].similarity_search_with_score(query, k=k * 3)
        docs = [_with_score(doc, score) for doc, score in results]
        return _dedupe_docs(docs, limit=k)

    def search(
        self,
        query: str,
        k_faq: int = 3,
        k_tickets: int = 3,
        k_guides: int = 3,
    ) -> list[Document]:
        docs: list[Document] = []
        docs.extend(self.search_collection("faq", query, k=k_faq))
        docs.extend(self.search_collection("tickets", query, k=k_tickets))
        docs.extend(self.search_collection("guides", query, k=k_guides))
        return sorted(docs, key=lambda doc: doc.metadata.get("score", float("inf")))


def build_retriever() -> TelecomRetriever:
    return TelecomRetriever()


def filter_by_threshold(docs: Iterable[Document], threshold: float) -> list[Document]:
    return [
        doc
        for doc in docs
        if doc.metadata.get("score", float("inf")) <= threshold
    ]
