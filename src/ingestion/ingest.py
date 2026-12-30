import logging
import uuid
from typing import Callable, Optional, Tuple

from langchain_chroma import Chroma

from src.embeddings.embedding_model import get_embedding_model
from src.loaders.pdf_loader import load_document

logger = logging.getLogger(__name__)

ADD_BATCH_SIZE = 64  # small enough for smooth progress updates; Chroma rejects very large inserts
PDF_READ_SHARE = 0.75  # reading takes about 3/4 of the time for a PDF (measured on a 339-page book)

# Called with (fraction done from 0.0 to 1.0, short description of the current step)
ProgressCallback = Callable[[float, str], None]


def ingest_document(
    file_path: str,
    source: Optional[str] = None,
    on_progress: Optional[ProgressCallback] = None,
) -> Tuple[Chroma, bool]:
    """Load, chunk and embed a document into its own fresh in-memory collection.

    Every call gets a unique collection. Without a collection name, all Chroma stores in
    one process share the default "langchain" collection, so a newly uploaded document
    would be mixed with every document uploaded before it.
    """
    report = on_progress or (lambda fraction, message: None)
    read_share = 0.0  # stays 0 for DOCX/TXT, which are read almost instantly

    def on_page(done: int, total: int) -> None:
        nonlocal read_share
        read_share = PDF_READ_SHARE
        report(read_share * done / total, f"Reading page {done} of {total}")

    report(0.0, "Opening document")
    documents, used_ocr = load_document(file_path, source, on_page)

    vectordb = Chroma(
        collection_name=f"doc_{uuid.uuid4().hex}",
        embedding_function=get_embedding_model(),
    )
    for i in range(0, len(documents), ADD_BATCH_SIZE):
        vectordb.add_documents(documents[i : i + ADD_BATCH_SIZE])
        done = min(i + ADD_BATCH_SIZE, len(documents))
        report(
            read_share + (1 - read_share) * done / len(documents),
            f"Indexing passage {done} of {len(documents)}",
        )

    logger.info(
        "Ingested %d chunks from %s (%s)",
        len(documents),
        source or file_path,
        "OCR used" if used_ocr else "text-based",
    )
    return vectordb, used_ocr


def discard_vectorstore(vectordb: Optional[Chroma]) -> None:
    """Free the memory held by a collection that is no longer needed."""
    if vectordb is None:
        return
    try:
        vectordb.delete_collection()
    except Exception as exc:  # already deleted or never created; nothing to free
        logger.debug("Could not delete collection: %s", exc)
