from typing import List, Tuple
from langchain_core.documents import Document
from pathlib import Path
import re

import pdfplumber
from pdf2image import convert_from_path
import pytesseract

from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from langchain_community.document_loaders import Docx2txtLoader, TextLoader


def clean_text(text: str) -> str:
    text = re.sub(r"-\s*\n", "", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ocr_page(pdf_path: str, page_number: int) -> str:
    images = convert_from_path(
        pdf_path,
        first_page=page_number + 1,
        last_page=page_number + 1,
        dpi=300
    )

    if not images:
        return ""

    text = pytesseract.image_to_string(
        images[0],
        lang="eng",
        config="--oem 3 --psm 6"
    )

    return clean_text(text)


def load_pdf(pdf_path: str) -> Tuple[List[Document], bool]:
    documents = []
    used_ocr = False

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    with pdfplumber.open(pdf_path) as pdf:
        chapter = "Unknown Chapter"

        for page_index, page in enumerate(pdf.pages):
            text = page.extract_text()

            if not text or len(text.strip()) < 20:
                text = ocr_page(pdf_path, page_index)
                if text:
                    used_ocr = True

            if not text or len(text.strip()) < 20:
                continue

            for line in text.splitlines():
                match = re.match(r"(Chapter|CHAPTER)\s+\d+[:.-]?\s*(.*)", line)
                if match:
                    chapter = line.strip()

            chunks = splitter.split_text(text)

            for chunk in chunks:
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "chapter": chapter,
                            "page": page_index + 1,
                            "source_type": "pdf"
                        }
                    )
                )

    return documents, used_ocr


def load_docx(docx_path: str) -> Tuple[List[Document], bool]:
    loader = Docx2txtLoader(docx_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    documents = []
    for d in docs:
        chunks = splitter.split_text(clean_text(d.page_content))
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source_type": "docx"}
                )
            )

    return documents, False


def load_txt(txt_path: str) -> Tuple[List[Document], bool]:
    loader = TextLoader(txt_path, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    documents = []
    for d in docs:
        chunks = splitter.split_text(clean_text(d.page_content))
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source_type": "txt"}
                )
            )

    return documents, False


def load_document(file_path: str) -> Tuple[List[Document], bool]:
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    if ext == ".docx":
        return load_docx(file_path)
    if ext == ".txt":
        return load_txt(file_path)

    raise ValueError(f"Unsupported file type: {ext}")




