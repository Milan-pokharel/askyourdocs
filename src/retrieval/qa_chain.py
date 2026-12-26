"""Question answering (with citations, streaming and chat history) and summarization."""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from src.config import (
    FETCH_K,
    HISTORY_TURNS,
    LLM_MODEL,
    LLM_REASONING_EFFORT,
    LLM_TEMPERATURE,
    RERANK_CANDIDATES,
    RETRIEVAL_MODE,
    RRF_K,
    SUMMARY_GROUP_CHARS,
    SUMMARY_MAX_CONCURRENCY,
    SUMMARY_MAX_INPUT_CHARS,
    SUMMARY_MIN_CHARS,
    TOP_K,
    USE_RERANKER,
    require_groq_key,
)
from src.retrieval.hybrid import hybrid_search
from src.retrieval.reranker import rerank

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "The document does not provide information on this topic."

# A chat message as stored by the UI: {"role": "user" | "assistant", "content": str}
History = Sequence[Dict[str, str]]


# --------------------------------------------------------------------------- prompts

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert assistant answering questions about a document.
Use ONLY the numbered context passages below. Never use outside knowledge.

Rules:
1. Give a clear, concise and complete answer in full sentences.
2. Combine information from several passages when needed.
3. After every claim, cite the passage(s) it came from as [1], [2], etc.
   Only cite numbers that appear in the context.
4. Do NOT invent facts that the passages don't support.
5. If the passages do not contain the answer, reply exactly:
   "{not_found}"
6. For processes, steps, strategies, challenges or recommendations, use bullet points
   starting with "- ".

Context:
{context}""",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the conversation so far and a follow-up message, rewrite the follow-up "
            "as a single standalone question that can be understood without the "
            "conversation. Resolve pronouns like 'it' or 'they' to what they refer to. "
            "If it is already standalone, return it unchanged. Output only the question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "Follow-up message: {question}"),
    ]
)

MAP_PROMPT = ChatPromptTemplate.from_template(
    "Summarize the key ideas of the following text faithfully and concisely. "
    "Do not add information that is not in the text.\n\nText:\n{text}"
)

REDUCE_PROMPT = ChatPromptTemplate.from_template(
    "Below are summaries of consecutive parts of {scope}. Combine them into one clear, "
    "well-structured summary: start with a 2-3 sentence overview, then list the key "
    "points as bullets starting with \"- \". Remove repetition and do not add "
    "information that is not in the summaries.\n\nSummaries:\n{text}"
)


# --------------------------------------------------------------------------- helpers

@lru_cache(maxsize=4)
def get_llm(model: str = LLM_MODEL) -> ChatGroq:
    require_groq_key()
    kwargs = {}
    if model.startswith("openai/gpt-oss") and LLM_REASONING_EFFORT:
        kwargs["reasoning_effort"] = LLM_REASONING_EFFORT
    return ChatGroq(model=model, temperature=LLM_TEMPERATURE, max_retries=5, **kwargs)


def _to_messages(history: History) -> List[BaseMessage]:
    recent = list(history)[-HISTORY_TURNS:]
    return [
        HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
        for m in recent
    ]


def source_label(doc: Document) -> str:
    """Human-readable location of a chunk, e.g. 'page 238 · Chapter 5 > ... > Invariance Tests'."""
    parts = []
    if "page" in doc.metadata:
        parts.append(f"page {doc.metadata['page']}")
    where = doc.metadata.get("section") or doc.metadata.get("chapter")
    if where:
        parts.append(where)
    return " · ".join(parts) or doc.metadata.get("source", "document")


def format_docs(docs: Sequence[Document]) -> str:
    """Render chunks as numbered plain-text passages (no Python reprs or raw metadata).

    Chunk text already starts with its "Section: ..." line, so the label only adds the page.
    """
    def label(doc: Document) -> str:
        page = doc.metadata.get("page")
        return f"page {page}" if page is not None else doc.metadata.get("source", "document")

    return "\n\n".join(f"[{i}] ({label(doc)})\n{doc.page_content}" for i, doc in enumerate(docs, 1))


def cited_sources(answer: str, docs: Sequence[Document]) -> List[tuple]:
    """Return [(number, doc), ...] for the passages the answer actually cites.

    Falls back to all retrieved passages if the model gave an answer but cited nothing,
    and to none if it said the document doesn't cover the question.
    """
    if NOT_FOUND_MESSAGE.lower() in answer.lower():
        return []
    numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    cited = [(n, docs[n - 1]) for n in numbers if 1 <= n <= len(docs)]
    return cited or list(enumerate(docs, 1))


# --------------------------------------------------------------------------- Q&A

def condense_question(question: str, history: History) -> str:
    """Rewrite a follow-up ('what about its drawbacks?') into a standalone search query."""
    if not history:
        return question
    chain = CONDENSE_PROMPT | get_llm() | StrOutputParser()
    standalone = chain.invoke({"history": _to_messages(history), "question": question})
    standalone = standalone.strip().strip('"')
    return standalone or question


def retrieve(vectordb, query: str) -> List[Document]:
    """Find the TOP_K chunks most likely to answer the query.

    hybrid (default): BM25 + vector candidates, merged, then re-ordered by the reranker.
    mmr: the original vector-only search, kept for comparison in the evaluation.
    """
    if RETRIEVAL_MODE == "mmr":
        return vectordb.max_marginal_relevance_search(query, k=TOP_K, fetch_k=FETCH_K)
    if RETRIEVAL_MODE != "hybrid":
        raise ValueError(f"Unknown RETRIEVAL_MODE {RETRIEVAL_MODE!r}; use 'hybrid' or 'mmr'")

    n_candidates = RERANK_CANDIDATES if USE_RERANKER else TOP_K
    candidates = hybrid_search(vectordb, query, k=n_candidates, fetch_k=FETCH_K, rrf_k=RRF_K)
    return rerank(query, candidates, top_n=TOP_K) if USE_RERANKER else candidates


@dataclass
class AnswerStream:
    """Retrieved passages plus a lazily-generated answer, so the UI can stream it."""

    question: str
    standalone_question: str
    docs: List[Document]
    tokens: Iterator[str]


def ask(vectordb, question: str, history: Optional[History] = None) -> AnswerStream:
    history = history or []
    standalone = condense_question(question, history)
    docs = retrieve(vectordb, standalone)
    logger.info("Q: %r -> standalone %r, %d passages", question, standalone, len(docs))

    if not docs:
        return AnswerStream(question, standalone, [], iter([NOT_FOUND_MESSAGE]))

    chain = QA_PROMPT | get_llm() | StrOutputParser()
    tokens = chain.stream(
        {
            "context": format_docs(docs),
            "history": _to_messages(history),
            "question": question,
            "not_found": NOT_FOUND_MESSAGE,
        }
    )
    return AnswerStream(question, standalone, docs, tokens)


# --------------------------------------------------------------------------- summaries

def list_chapters(vectordb) -> Dict[int, str]:
    metadatas = vectordb.get(include=["metadatas"])["metadatas"]
    return {
        m["chapter_num"]: m["chapter"]
        for m in metadatas
        if m.get("chapter_num")
    }


def _group_texts(texts: Sequence[str], max_chars: int) -> List[str]:
    """Pack consecutive texts into groups of up to max_chars to minimize LLM calls."""
    groups, current, size = [], [], 0
    for text in texts:
        if current and size + len(text) > max_chars:
            groups.append("\n\n".join(current))
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        groups.append("\n\n".join(current))
    return groups


def _sample_evenly(texts: Sequence[str], max_chars: int) -> List[str]:
    """Pick chunks spread evenly across the text (in order) until max_chars is used.

    Even spacing keeps every part of a long document represented, which matters more for
    a summary than reading every single chunk.
    """
    total = sum(len(t) for t in texts)
    if total <= max_chars:
        return list(texts)
    keep = max(1, int(len(texts) * max_chars / total))
    step = len(texts) / keep
    return [texts[int(i * step)] for i in range(keep)]


def summarize(vectordb, chapter_num: Optional[int] = None) -> str:
    """Map-reduce summary of the whole document or one chapter.

    Chunks are packed into large groups so few LLM calls are needed, the map step runs in
    parallel, and the reduce step repeats until the partial summaries fit in one call.
    Input is capped at SUMMARY_MAX_INPUT_CHARS (evenly sampled) so a whole book stays
    within Groq's free-tier tokens-per-minute limit.
    """
    if chapter_num is not None:
        result = vectordb.get(where={"chapter_num": chapter_num}, include=["documents", "metadatas"])
        if not result["documents"]:
            chapters = list_chapters(vectordb)
            if not chapters:
                return (
                    f"I couldn't find Chapter {chapter_num}: no chapter headings were "
                    "detected in this document. Try asking for a summary of the whole document."
                )
            available = ", ".join(str(n) for n in sorted(chapters))
            return f"I couldn't find Chapter {chapter_num}. Detected chapters: {available}."
        scope = list_chapters(vectordb).get(chapter_num) or f"Chapter {chapter_num}"
    else:
        result = vectordb.get(include=["documents", "metadatas"])
        scope = "a document"

    ordered = sorted(
        zip(result["documents"], result["metadatas"]),
        key=lambda pair: pair[1].get("chunk_index", 0),
    )
    texts = [text for text, _ in ordered]

    if sum(len(t) for t in texts) < SUMMARY_MIN_CHARS:
        return "There is too little text in this section to produce a reliable summary."

    sampled = _sample_evenly(texts, SUMMARY_MAX_INPUT_CHARS)
    coverage = sum(len(t) for t in sampled) / sum(len(t) for t in texts)

    llm = get_llm()
    config = {"max_concurrency": SUMMARY_MAX_CONCURRENCY}

    groups = _group_texts(sampled, SUMMARY_GROUP_CHARS)
    logger.info(
        "Summarizing %s: %d/%d chunks (%.0f%% of text) in %d groups",
        scope, len(sampled), len(texts), coverage * 100, len(groups),
    )
    partials = (MAP_PROMPT | llm | StrOutputParser()).batch(
        [{"text": g} for g in groups], config=config
    )

    reduce_chain = REDUCE_PROMPT | llm | StrOutputParser()
    while len(partials) > 1 and sum(len(p) for p in partials) > SUMMARY_GROUP_CHARS:
        groups = _group_texts(partials, SUMMARY_GROUP_CHARS)
        if len(groups) == len(partials):  # partials too long to pack; reducing again won't help
            break
        partials = reduce_chain.batch(
            [{"text": g, "scope": scope} for g in groups], config=config
        )

    summary = reduce_chain.invoke({"text": "\n\n".join(partials), "scope": scope})
    if coverage < 0.98:
        summary += (
            f"\n\n_Summary built from evenly spaced passages covering about "
            f"{coverage:.0%} of the text; ask specific questions for details._"
        )
    return summary
