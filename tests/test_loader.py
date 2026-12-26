from src.loaders import pdf_loader
from src.loaders.pdf_loader import _build_documents, _parse_chapter_heading, clean_text, load_document


def test_clean_text_keeps_unicode_and_paragraphs():
    text = "Café costs €5 — “quoted”.\n\n\n\nNew  para-\ngraph here."
    cleaned = clean_text(text)
    assert "Café" in cleaned and "€5" in cleaned and "“quoted”" in cleaned
    assert "paragraph" in cleaned
    assert "\n\n" in cleaned and "\n\n\n" not in cleaned


def test_chapter_heading_detection():
    assert _parse_chapter_heading("Chapter 3: Data Engineering") == (3, "Chapter 3: Data Engineering")
    assert _parse_chapter_heading("CHAPTER IV Training") == (4, "CHAPTER IV Training")
    # table-of-contents line ending in a page number
    assert _parse_chapter_heading("Chapter 3 Data Engineering ........ 45") is None
    # a sentence that merely mentions a chapter
    assert _parse_chapter_heading("see Chapter 5 for details") is None


def test_chunks_map_to_correct_page_and_chapter(monkeypatch):
    monkeypatch.setattr(pdf_loader, "CHUNK_SIZE", 200)
    monkeypatch.setattr(pdf_loader, "CHUNK_OVERLAP", 0)
    page1 = "Chapter 1: Intro\n" + "alpha sentence here. " * 15
    page2 = "Chapter 2: Methods\n" + "beta sentence here. " * 15
    docs = _build_documents([(page1, 1), (page2, 2)], "book.pdf", "pdf", heading_scan_lines=5)

    alpha = [d for d in docs if "alpha" in d.page_content and "beta" not in d.page_content]
    beta = [d for d in docs if "beta" in d.page_content and "alpha" not in d.page_content]
    assert alpha and beta
    assert all(d.metadata["page"] == 1 and d.metadata["chapter_num"] == 1 for d in alpha)
    assert all(d.metadata["page"] == 2 and d.metadata["chapter_num"] == 2 for d in beta)
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))


def test_load_txt(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Chapter 1 Basics\nRAG retrieves passages before generating.\n", encoding="utf-8")
    docs, used_ocr = load_document(str(path))
    assert not used_ocr
    assert docs[0].metadata["source"] == "notes.txt"
    assert docs[0].metadata["chapter_num"] == 1


def test_empty_and_unsupported_files(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   ", encoding="utf-8")
    for path in (empty, tmp_path / "file.xyz"):
        if not path.exists():
            path.write_text("x")
        try:
            load_document(str(path))
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {path.name}")


def test_short_chapters_are_not_merged_into_one_chunk():
    text = "Chapter 1 Retrieval\nRAG retrieves passages.\n\nChapter 2 Evaluation\nHit rate and faithfulness."
    docs = _build_documents([(text, None)], "notes.txt", "txt", heading_scan_lines=None)
    assert [d.metadata["chapter_num"] for d in docs] == [1, 2]
    assert "Evaluation" not in docs[0].page_content
