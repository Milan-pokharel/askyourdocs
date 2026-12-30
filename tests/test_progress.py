import pytest

from src.ingestion import ingest
from src.ingestion.ingest import ingest_document
from src.loaders import pdf_loader


class FakePage:
    chars = []

    def extract_text(self):
        return "A sentence with enough words to be indexed. " * 30


class FakePDF:
    pages = [FakePage() for _ in range(4)]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize("name", ["book.pdf", "notes.txt"])
def test_progress_rises_from_0_to_100_percent(name, tmp_path, monkeypatch, fake_embeddings):
    monkeypatch.setattr(pdf_loader.pdfplumber, "open", lambda path: FakePDF())
    monkeypatch.setattr(ingest, "ADD_BATCH_SIZE", 2)
    path = tmp_path / name
    path.write_text("A sentence with enough words to be indexed. " * 100)

    updates = []
    ingest_document(str(path), on_progress=lambda fraction, message: updates.append((fraction, message)))

    fractions = [fraction for fraction, _ in updates]
    assert fractions[0] == 0.0
    assert fractions[-1] == pytest.approx(1.0)
    assert fractions == sorted(fractions)
    assert len(set(fractions)) > 3
    assert any("page 4 of 4" in message for _, message in updates) == name.endswith(".pdf")
