from langchain_core.documents import Document

from src.ingestion.ingest import ingest_document
from src.retrieval.hybrid import BM25Index, get_bm25_index, hybrid_search, reciprocal_rank_fusion, tokenize


def _doc(i):
    return Document(id=str(i), page_content=f"doc {i}")


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is SMOTE, and how does it work?") == ["smote", "work"]


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    a, b, c, d = (_doc(i) for i in "abcd")
    fused = reciprocal_rank_fusion([[a, b, c], [c, d, a]])
    assert [x.id for x in fused][:2] == ["a", "c"]  # in both lists
    assert {x.id for x in fused} == {"a", "b", "c", "d"}


def _book(tmp_path, fake_embeddings):
    path = tmp_path / "book.txt"
    path.write_text(
        "Oversampling methods. SMOTE synthesizes new minority class samples.\n\n"
        + "Unrelated filler about cooking and travel. " * 60
        + "\n\nModel calibration means predicted probabilities match real frequencies.",
        encoding="utf-8",
    )
    db, _ = ingest_document(str(path))
    return db


def test_bm25_finds_exact_term(tmp_path, fake_embeddings):
    db = _book(tmp_path, fake_embeddings)
    hits = BM25Index(db).search("What is SMOTE?", k=3)
    assert hits and "SMOTE" in hits[0].page_content
    assert BM25Index(db).search("the of and", k=3) == []  # only stopwords


def test_hybrid_search_surfaces_keyword_match_and_caches_index(tmp_path, fake_embeddings):
    db = _book(tmp_path, fake_embeddings)
    results = hybrid_search(db, "What is SMOTE?", k=2, fetch_k=10)
    assert len(results) == 2
    assert any("SMOTE" in d.page_content for d in results)
    assert get_bm25_index(db) is get_bm25_index(db)


def test_rerank_orders_by_cross_encoder_score(monkeypatch):
    from src.retrieval import reranker

    class FakeCrossEncoder:
        def predict(self, pairs, show_progress_bar=False):
            return [1.0 if "answer" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(reranker, "get_reranker", lambda: FakeCrossEncoder())
    docs = [Document(page_content=t) for t in ["noise", "the answer", "more noise"]]
    assert [d.page_content for d in reranker.rerank("q", docs, top_n=2)] == ["the answer", "noise"]
    assert reranker.rerank("q", [], top_n=2) == []
