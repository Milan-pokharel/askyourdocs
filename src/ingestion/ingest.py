import logging
import uuid
from typing import Optional, Tuple

from langchain_chroma import Chroma

from src.embeddings.embedding_model import get_embedding_model
from src.loaders.pdf_loader import load_document

logger = logging.getLogger(__name__)

ADD_BATCH_SIZE = 500  # Chroma rejects very large single inserts


def ingest_document(file_path: str, source: Optional[str] = None) -> Tuple[Chroma, bool]:
    """Load, chunk and embed a document into its own fresh in-memory collection.

    Every call gets a unique collection. Without a collection name, all Chroma stores in
    one process share the default "langchain" collection, so a newly uploaded document
    would be mixed with every document uploaded before it.
    """
    documents, used_ocr = load_document(file_path, source)

    vectordb = Chroma(
        collection_name=f"doc_{uuid.uuid4().hex}",
        embedding_function=get_embedding_model(),
    )
    for i in range(0, len(documents), ADD_BATCH_SIZE):
        vectordb.add_documents(documents[i : i + ADD_BATCH_SIZE])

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
