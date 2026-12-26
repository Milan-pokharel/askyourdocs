from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from src.ingestion.ingest import ingest_document
from src.retrieval import qa_chain
from src.retrieval.qa_chain import NOT_FOUND_MESSAGE, cited_sources, format_docs, source_label, summarize


def _docs():
    return [
        Document(page_content="first", metadata={"page": 1, "chapter": "Chapter 1: A"}),
        Document(page_content="second", metadata={"page": 2, "chapter": ""}),
        Document(page_content="third", metadata={"source": "x.txt"}),
    ]


def test_format_docs_is_clean_numbered_text():
    out = format_docs(_docs())
    assert out.startswith("[1] (page 1)\nfirst")
    assert "[3] (x.txt)\nthird" in out
    assert "Document(" not in out and "metadata" not in out


def test_cited_sources():
    docs = _docs()
    assert [n for n, _ in cited_sources("A [3] and B [1][9].", docs)] == [1, 3]
    assert len(cited_sources("No citations here.", docs)) == 3
    assert cited_sources(NOT_FOUND_MESSAGE, docs) == []


def test_each_upload_gets_an_isolated_collection(tmp_path, fake_embeddings):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("Document A talks about apples.", encoding="utf-8")
    b.write_text("Document B talks about bananas.", encoding="utf-8")
    db_a, _ = ingest_document(str(a))
    db_b, _ = ingest_document(str(b))
    assert db_b.get()["documents"] == ["Document B talks about bananas."]
    assert db_a.get()["documents"] == ["Document A talks about apples."]


def test_summarize_chapter_uses_chapter_number(tmp_path, fake_embeddings, monkeypatch):
    text = "Chapter 1: Intro\n" + "intro words. " * 60 + "\n\nChapter 2: Deep Dive\n" + "deep words. " * 60
    path = tmp_path / "book.txt"
    path.write_text(text, encoding="utf-8")
    db, _ = ingest_document(str(path))

    seen = []

    class RecordingLLM(FakeListChatModel):
        def invoke(self, input, config=None, **kwargs):
            seen.append(str(input))
            return super().invoke(input, config, **kwargs)

    llm = RecordingLLM(responses=["partial summary"] * 50)
    monkeypatch.setattr(qa_chain, "get_llm", lambda: llm)

    assert summarize(db, chapter_num=2) == "partial summary"
    joined = "\n".join(seen)
    assert "deep words" in joined and "intro words" not in joined
    assert "Detected chapters: 1, 2" in summarize(db, chapter_num=7)


def test_sample_evenly_covers_whole_text_within_budget():
    texts = [f"chunk{i:03d}" + "x" * 92 for i in range(100)]  # 100 chunks x 100 chars
    sampled = qa_chain._sample_evenly(texts, 1000)
    assert sum(len(t) for t in sampled) <= 1000
    assert sampled[0] == texts[0] and sampled[-1].startswith("chunk09")  # start to end
    assert sampled == sorted(sampled)  # document order preserved
    assert qa_chain._sample_evenly(texts[:5], 1000) == texts[:5]


def test_source_label_prefers_section_path():
    doc = Document(page_content="x", metadata={"page": 238, "chapter": "Chapter 5", "section": "Chapter 5 > Invariance Tests"})
    assert source_label(doc) == "page 238 · Chapter 5 > Invariance Tests"
    assert source_label(_docs()[0]) == "page 1 · Chapter 1: A"
