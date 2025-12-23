
from typing import Tuple, Any
from langchain_chroma import Chroma

from src.loaders.pdf_loader import load_document
from src.embeddings.embedding_model import get_embedding_model


def ingest_document(file_path: str) -> Tuple[Any, bool]:
    documents, used_ocr = load_document(file_path)

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=get_embedding_model()
    )

    print(
        f"Ingested {len(documents)} chunks "
        f"({'OCR used' if used_ocr else 'text-based'})"
    )

    return vectordb, used_ocr




