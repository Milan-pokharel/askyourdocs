"""Hybrid retrieval: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion.

Vector search matches meaning, so it handles paraphrases well but misses short exact terms
("SMOTE", "MNAR"). BM25 matches exact words, so it is the opposite. Fusing both rankings
keeps the strengths of each.
"""

import re
import threading
import weakref
from typing import Dict, List, Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+")
_STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in into is it its me my "
    "of on or so that the their them then there these they this to was we what when where "
    "which who why will with you your about between does did should would could".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Keyword index over every chunk stored in a Chroma collection."""

    def __init__(self, vectordb) -> None:
        data = vectordb.get(include=["documents", "metadatas"])
        self.ids: List[str] = data["ids"]
        self.docs: List[Document] = [
            Document(id=i, page_content=text, metadata=meta or {})
            for i, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    def search(self, query: str, k: int) -> List[Document]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]


# One BM25 index per vector store, freed automatically when the store is garbage-collected
# (e.g. after a new upload replaces it). Building it takes well under a second per book.
_indexes: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def get_bm25_index(vectordb) -> BM25Index:
    with _lock:
        index = _indexes.get(vectordb)
        if index is None:
            index = BM25Index(vectordb)
            _indexes[vectordb] = index
        return index


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Document]], k: int = 60
) -> List[Document]:
    """Merge ranked lists: each document scores sum(1 / (k + rank)) over the lists it is in.

    RRF uses only ranks, not raw scores, so BM25 and cosine scores (different scales) can
    be combined without tuning. k=60 is the value from the original RRF paper.
    """
    scores: Dict[str, float] = {}
    docs: Dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            key = doc.id or doc.page_content
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs.setdefault(key, doc)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


def hybrid_search(vectordb, query: str, k: int, fetch_k: int, rrf_k: int = 60) -> List[Document]:
    vector_hits = vectordb.similarity_search(query, k=fetch_k)
    keyword_hits = get_bm25_index(vectordb).search(query, k=fetch_k)
    return reciprocal_rank_fusion([vector_hits, keyword_hits], k=rrf_k)[:k]
