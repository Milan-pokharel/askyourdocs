"""Load PDF / DOCX / TXT files into chunked LangChain Documents with page and chapter metadata."""

import bisect
import logging
import re
import unicodedata
from pathlib import Path
from typing import List, Optional, Tuple

import pdfplumber
from langchain_community.document_loaders import Docx2txtLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.utils.text_utils import parse_number

logger = logging.getLogger(__name__)
# pdfminer logs a harmless warning for every malformed font descriptor; hundreds per book.
logging.getLogger("pdfminer").setLevel(logging.ERROR)

MIN_PAGE_CHARS = 20          # a page with less extractable text than this is treated as scanned
PDF_HEADING_SCAN_LINES = 5   # chapter headings are looked for only near the top of a PDF page

_CHAPTER_RE = re.compile(
    r"^\s*chapter\s+(\d+|[ivxlcdm]+)\b[\s:.\-\u2013\u2014]*(.*)$", re.IGNORECASE
)
# Table-of-contents lines end in a page number ("Chapter 3 Data ....... 45").
_TOC_LINE_RE = re.compile(r"(\.{2,}|\s)\s*\d+\s*$")


def clean_text(text: str) -> str:
    """Normalize text without destroying non-English characters or paragraph structure."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join words hyphenated across lines
    text = re.sub(r"[^\S\n]+", " ", text)                  # collapse spaces/tabs, keep newlines
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)   # drop control characters
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)                 # keep paragraph breaks for the splitter
    return text.strip()


def _parse_chapter_heading(line: str) -> Optional[Tuple[int, str]]:
    """Return (chapter_number, heading) if the line looks like a real chapter heading."""
    line = line.strip()
    if not line or len(line) > 100:
        return None
    match = _CHAPTER_RE.match(line)
    if not match or _TOC_LINE_RE.search(line):
        return None
    number = parse_number(match.group(1))
    if number is None:
        return None
    return number, line


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )


def _build_documents(
    segments: List[Tuple[str, Optional[int]]],
    source: str,
    source_type: str,
    heading_scan_lines: Optional[int],
) -> List[Document]:
    """Join segments (pages) into one text, split it, and map each chunk back to page/chapter.

    Splitting the joined text (instead of page by page) means a sentence that runs across a
    page break stays in one chunk.
    """
    parts: List[str] = []
    seg_offsets: List[int] = []
    seg_pages: List[Optional[int]] = []
    chapter_offsets: List[int] = []
    chapters: List[Tuple[int, str]] = []

    offset = 0
    for text, page in segments:
        seg_offsets.append(offset)
        seg_pages.append(page)

        lines = text.split("\n")
        scan = lines if heading_scan_lines is None else lines[:heading_scan_lines]
        line_offset = offset
        for line in scan:
            parsed = _parse_chapter_heading(line)
            if parsed:
                chapter_offsets.append(line_offset)
                chapters.append(parsed)
                if heading_scan_lines is not None:
                    break  # a PDF page starts at most one chapter

            line_offset += len(line) + 1

        parts.append(text)
        offset += len(text) + 2  # "\n\n" separator

    full_text = "\n\n".join(parts)

    # Split each chapter separately so no chunk straddles two chapters.
    boundaries = [0] + chapter_offsets + [len(full_text)]
    section_chapters = [(0, "")] + chapters
    located = []  # (absolute start offset, text, (chapter_num, chapter))
    splitter = _splitter()
    for i, chapter_info in enumerate(section_chapters):
        sec_start, sec_end = boundaries[i], boundaries[i + 1]
        section = full_text[sec_start:sec_end]
        if not section.strip():
            continue
        for chunk in splitter.create_documents([section]):
            located.append(
                (sec_start + chunk.metadata.get("start_index", 0), chunk.page_content, chapter_info)
            )

    documents = []
    for chunk_index, (start, content, (chapter_num, chapter)) in enumerate(located):
        page = seg_pages[max(bisect.bisect_right(seg_offsets, start) - 1, 0)]

        metadata = {
            "source": source,
            "source_type": source_type,
            "chunk_index": chunk_index,  # document order; Chroma.get() doesn't preserve it
            "chapter": chapter,
            "chapter_num": chapter_num,  # 0 = no chapter detected (Chroma metadata can't be None)
        }
        if page is not None:
            metadata["page"] = page
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def ocr_page(pdf_path: str, page_number: int) -> str:
    # Imported lazily: OCR needs the tesseract and poppler system packages, and text-based
    # documents shouldn't fail just because they're missing.
    import pytesseract
    from pdf2image import convert_from_path

    images = convert_from_path(
        pdf_path, first_page=page_number + 1, last_page=page_number + 1, dpi=300
    )
    if not images:
        return ""
    return pytesseract.image_to_string(images[0], lang="eng", config="--oem 3 --psm 6")


def load_pdf(pdf_path: str, source: str) -> Tuple[List[Document], bool]:
    segments: List[Tuple[str, Optional[int]]] = []
    used_ocr = False

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            text = clean_text(page.extract_text() or "")

            if len(text) < MIN_PAGE_CHARS:
                try:
                    text = clean_text(ocr_page(pdf_path, page_index))
                except Exception as exc:  # missing tesseract/poppler, corrupt page image, ...
                    logger.warning("OCR failed on page %d: %s", page_index + 1, exc)
                    text = ""
                if text:
                    used_ocr = True

            if len(text) >= MIN_PAGE_CHARS:
                segments.append((text, page_index + 1))

    return _build_documents(segments, source, "pdf", PDF_HEADING_SCAN_LINES), used_ocr


def _load_plain(docs: List[Document], source: str, source_type: str) -> List[Document]:
    text = "\n\n".join(clean_text(d.page_content) for d in docs)
    return _build_documents([(text, None)], source, source_type, heading_scan_lines=None)


def load_document(file_path: str, source: Optional[str] = None) -> Tuple[List[Document], bool]:
    """Load a supported file. Returns (chunks, used_ocr). Raises ValueError on bad input."""
    path = Path(file_path)
    source = source or path.name
    ext = path.suffix.lower()

    if ext == ".pdf":
        documents, used_ocr = load_pdf(file_path, source)
    elif ext == ".docx":
        documents, used_ocr = _load_plain(Docx2txtLoader(file_path).load(), source, "docx"), False
    elif ext == ".txt":
        loader = TextLoader(file_path, autodetect_encoding=True)
        documents, used_ocr = _load_plain(loader.load(), source, "txt"), False
    else:
        raise ValueError(f"Unsupported file type: {ext or '(none)'}")

    if not documents:
        raise ValueError(
            "No readable text was found in this document. If it is a scanned PDF, "
            "make sure tesseract and poppler are installed for OCR."
        )
    return documents, used_ocr
