"""
Builds the scored RAG chain for Telecom Support Chat.
"""
from collections.abc import Iterator
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from retriever import build_retriever, filter_by_threshold

SIMILARITY_THRESHOLD = 1.2
FALLBACK_RESPONSE = "I don't know based on the available support knowledge. Please call 611 for help."

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.
Your job is to help customers resolve technical issues with their mobile service.

Use ONLY the context below to answer the customer's question.
The context can include FAQ entries, past support tickets, and guide pages.

Cite every factual claim with the exact source label shown in the context, such as
[FAQ: faq_id=3, category=billing], [Ticket: TK-004, category=roaming], or
[Guide: page 2, chunk 5].
Do not invent or shorten citation labels.

If the context does not contain enough information to answer confidently, say so
clearly and suggest the customer call 611 or use the MyTelecom app.

Conversation history:
{history}

Context:
{context}
"""


def _citation_label(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown")
    if source == "faq":
        return (
            f"FAQ: faq_id={doc.metadata.get('faq_id', 'unknown')}, "
            f"category={doc.metadata.get('category', 'unknown')}"
        )
    if source == "ticket":
        return (
            f"Ticket: {doc.metadata.get('ticket_id', 'unknown')}, "
            f"category={doc.metadata.get('category', 'unknown')}"
        )
    if source == "guide":
        page = doc.metadata.get("page", "unknown")
        if isinstance(page, int):
            page += 1
        return f"Guide: page {page}, chunk {doc.metadata.get('chunk_index', 'unknown')}"
    return source.upper()


def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        score = doc.metadata.get("score")
        score_text = f"\nRetrieval score: {score:.4f}" if isinstance(score, float) else ""
        sections.append(f"[{_citation_label(doc)}]{score_text}\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def _normalize_input(value: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, str):
        return {"question": value, "history": []}
    return {
        "question": value.get("question", ""),
        "history": value.get("history", []),
    }


def _format_history(messages: list[dict[str, str]], limit: int = 8) -> str:
    if not messages:
        return "No prior conversation."

    recent = messages[-limit:]
    lines = []
    for message in recent:
        role = message.get("role", "user").title()
        content = message.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No prior conversation."


class TelecomRagChain:
    def __init__(self, use_memory: bool = True, similarity_threshold: float = SIMILARITY_THRESHOLD) -> None:
        self.use_memory = use_memory
        self.similarity_threshold = similarity_threshold
        self.retriever = build_retriever()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        self.answer_chain = None

    def _get_answer_chain(self):
        if self.answer_chain is not None:
            return self.answer_chain

        llm = ChatGroq(
            model="qwen/qwen3-32b",
            temperature=0,
            max_tokens=None,
            reasoning_format="parsed",
            timeout=None,
            max_retries=2,
        )
        self.answer_chain = self.prompt | llm | StrOutputParser()
        return self.answer_chain

    def _prepare(self, value: str | dict[str, Any]) -> dict[str, str]:
        data = _normalize_input(value)
        question = data["question"]
        retrieved_docs = self.retriever.search(question)
        relevant_docs = filter_by_threshold(retrieved_docs, self.similarity_threshold)

        if not relevant_docs:
            return {"fallback": FALLBACK_RESPONSE}

        history = _format_history(data["history"]) if self.use_memory else "Memory is off."
        return {
            "question": question,
            "history": history,
            "context": _format_docs(relevant_docs),
        }

    def invoke(self, value: str | dict[str, Any]) -> str:
        prepared = self._prepare(value)
        if "fallback" in prepared:
            return prepared["fallback"]
        return self._get_answer_chain().invoke(prepared)

    def stream(self, value: str | dict[str, Any]) -> Iterator[str]:
        prepared = self._prepare(value)
        if "fallback" in prepared:
            yield prepared["fallback"]
            return
        yield from self._get_answer_chain().stream(prepared)


def build_chain(use_memory: bool = True) -> TelecomRagChain:
    return TelecomRagChain(use_memory=use_memory)
