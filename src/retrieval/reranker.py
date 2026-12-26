"""Cross-encoder reranking.

Embedding search scores the question and each chunk separately, then compares vectors,
which is fast but coarse. A cross-encoder reads the question and a chunk together and
scores how well that chunk answers the question. It is too slow to run over a whole book,
so it is only used to re-order the ~20 candidates that hybrid search returns.
Runs locally: no LLM tokens are used.
"""

from functools import lru_cache
from typing import List, Sequence

from langchain_core.documents import Document

from src.config import RERANKER_MODEL


@lru_cache(maxsize=2)
def get_reranker(model_name: str = RERANKER_MODEL):
    from sentence_transformers import CrossEncoder  # heavy import, only when reranking

    return CrossEncoder(model_name, max_length=512)


def rerank(query: str, docs: Sequence[Document], top_n: int) -> List[Document]:
    """Return the top_n docs ordered by cross-encoder relevance to the query."""
    if not docs:
        return []
    scores = get_reranker().predict([(query, d.page_content) for d in docs], show_progress_bar=False)
    order = sorted(range(len(docs)), key=lambda i: float(scores[i]), reverse=True)
    return [docs[i] for i in order[:top_n]]
