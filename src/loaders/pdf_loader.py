"""Load PDF / DOCX / TXT files into chunked LangChain Documents with page, chapter and section metadata."""

import bisect
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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
MIN_SECTION_CHARS = 60       # sections shorter than this are merged into the next one
SECTION_PREFIX_LEVELS = 2    # heading levels prepended to each chunk's text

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


@dataclass
class Heading:
    offset: int  # character offset within its segment's text
    level: int   # 1 = largest (chapter title) ... 4 = bold at body-text size
    title: str


# A segment is one page of text (page number is None for DOCX/TXT) plus the headings on it.
Segment = Tuple[str, Optional[int], List[Heading]]


def _is_bold(fontname: str) -> bool:
    name = fontname.lower()
    return any(tag in name for tag in ("bold", "black", "heavy", "semibold", "demi"))


def _looks_like_heading(text: str) -> bool:
    return (
        3 <= len(text) <= 90
        and len(text.split()) <= 14
        and (text[0].isupper() or text[0].isdigit())
        and any(ch.isalpha() for ch in text)
        and not text.endswith((".", ",", ";", ":"))
    )


def _heading_level(size: float, body_size: float) -> int:
    ratio = size / body_size if body_size else 1.0
    if ratio >= 1.8:
        return 1
    if ratio >= 1.3:
        return 2
    if ratio >= 1.05:
        return 3
    return 4


def find_pdf_headings(page, page_text: str) -> List[Heading]:
    """Find headings on a pdfplumber page: whole lines set in a bold font.

    Font size relative to the page's body text gives the level; sizes are compared per page
    because some PDFs scale pages differently. Inline bold words never qualify, because
    the whole line must be bold. Wrapped headings (two bold lines in a row) are merged.
    """
    sizes = Counter(round(c["size"], 1) for c in page.chars if c["text"].strip())
    if not sizes:
        return []
    body_size = sizes.most_common(1)[0][0]

    headings: List[Heading] = []
    cursor = 0
    previous_was_heading = False
    for line in page.extract_text_lines(return_chars=True, strip=True):
        chars = [c for c in line["chars"] if c["text"].strip()]
        title = clean_text(line["text"])
        if not chars or not all(_is_bold(c["fontname"]) for c in chars) or not _looks_like_heading(title):
            previous_was_heading = False
            continue
        level = _heading_level(max(c["size"] for c in chars), body_size)
        pos = page_text.find(title, cursor)
        if pos < 0:
            previous_was_heading = False
            continue
        if previous_was_heading and headings[-1].level == level:
            headings[-1].title += " " + title  # second line of a wrapped heading
        else:
            headings.append(Heading(pos, level, title))
        cursor = pos + len(title)
        previous_was_heading = True
    return headings


def _build_documents(
    segments: List[Segment],
    source: str,
    source_type: str,
    heading_scan_lines: Optional[int],
) -> List[Document]:
    """Join segments (pages) into one text, split it into chunks, and attach page, chapter
    and section metadata to each chunk.

    - Splitting the joined text (not page by page) keeps sentences across page breaks intact.
    - Text is cut at every chapter and heading first, so a chunk never straddles two
      sections and a heading is never separated from the paragraph it introduces.
    - Each chunk's text starts with the last levels of its section path ("Section: Evaluation
      Methods > Invariance Tests") so keyword and vector search can match words that only
      appear in headings. The full path is kept in metadata["section"] for citations.
    """
    parts: List[str] = []
    seg_offsets: List[int] = []
    seg_pages: List[Optional[int]] = []
    # Structural events in document order: (offset, kind, payload)
    events: List[Tuple[int, int, object]] = []
    CHAPTER, HEADING = 0, 1  # chapters sort first when both start at the same offset

    offset = 0
    for text, page, headings in segments:
        seg_offsets.append(offset)
        seg_pages.append(page)

        lines = text.split("\n")
        scan = lines if heading_scan_lines is None else lines[:heading_scan_lines]
        line_offset = offset
        for line in scan:
            parsed = _parse_chapter_heading(line)
            if parsed:
                events.append((line_offset, CHAPTER, parsed))
                if heading_scan_lines is not None:
                    break  # a PDF page starts at most one chapter
            line_offset += len(line) + 1

        for h in headings:
            events.append((offset + h.offset, HEADING, h))

        parts.append(text)
        offset += len(text) + 2  # "\n\n" separator

    full_text = "\n\n".join(parts)
    events.sort(key=lambda e: (e[0], e[1]))

    # Section boundaries. Chapter starts are always kept. A heading closer than
    # MIN_SECTION_CHARS to the previous boundary is merged into it, so a chapter title
    # directly followed by a heading doesn't become a chunk of its own.
    chapter_starts = {e[0] for e in events if e[1] == CHAPTER}
    boundaries: List[int] = []
    for b in sorted({0, *(e[0] for e in events)}):
        if not boundaries or b in chapter_starts or b - boundaries[-1] >= MIN_SECTION_CHARS:
            boundaries.append(b)
    boundaries.append(len(full_text))

    splitter = _splitter()
    located = []  # (absolute start, chunk text, chapter_num, chapter, section path)
    chapter_num, chapter = 0, ""
    stack: List[Tuple[int, str]] = []  # open headings as (level, title)
    next_event = 0
    for sec_start, sec_end in zip(boundaries, boundaries[1:]):
        # Apply every event that starts inside this section (normally at its very start).
        while next_event < len(events) and events[next_event][0] < sec_end:
            _, kind, payload = events[next_event]
            next_event += 1
            if kind == CHAPTER:
                chapter_num, chapter = payload
                stack = [(0, chapter)]  # level 0 keeps the chapter above every heading
            else:
                if stack and payload.title == stack[0][1]:
                    continue  # the chapter title itself, already on the stack
                while stack and stack[-1][0] >= payload.level:
                    stack.pop()
                stack.append((payload.level, payload.title))

        section_text = full_text[sec_start:sec_end]
        if not section_text.strip():
            continue
        path = " > ".join(title for _, title in stack)
        for chunk in splitter.create_documents([section_text]):
            located.append(
                (sec_start + chunk.metadata.get("start_index", 0), chunk.page_content,
                 chapter_num, chapter, path)
            )

    documents = []
    for chunk_index, (start, content, ch_num, ch_title, path) in enumerate(located):
        page = seg_pages[max(bisect.bisect_right(seg_offsets, start) - 1, 0)]
        metadata = {
            "source": source,
            "source_type": source_type,
            "chunk_index": chunk_index,  # document order; Chroma.get() doesn't preserve it
            "chapter": ch_title,
            "chapter_num": ch_num,  # 0 = no chapter detected (Chroma metadata can't be None)
            "section": path,
        }
        if page is not None:
            metadata["page"] = page
        # Only the last two levels go into the searchable text: the full path repeats the same
        # chapter words in every chunk of a chapter, which measurably hurt ranking (eval Hit@1
        # 56.8% with the full path vs 62.2% with two levels). Citations keep the full path.
        short_path = " > ".join(path.split(" > ")[-SECTION_PREFIX_LEVELS:])
        text = f"Section: {short_path}\n{content}" if path else content
        documents.append(Document(page_content=text, metadata=metadata))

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


def load_pdf(
    pdf_path: str, source: str, on_page: Optional[Callable[[int, int], None]] = None
) -> Tuple[List[Document], bool]:
    """on_page(pages_done, total_pages) is called after each page, e.g. for a progress bar."""
    segments: List[Segment] = []
    used_ocr = False

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for page_index, page in enumerate(pdf.pages):
            text = clean_text(page.extract_text() or "")
            headings: List[Heading] = []

            if len(text) < MIN_PAGE_CHARS:
                try:
                    text = clean_text(ocr_page(pdf_path, page_index))
                except Exception as exc:  # missing tesseract/poppler, corrupt page image, ...
                    logger.warning("OCR failed on page %d: %s", page_index + 1, exc)
                    text = ""
                if text:
                    used_ocr = True
            else:
                try:
                    headings = find_pdf_headings(page, text)
                except Exception as exc:  # unusual font data; chunks just lack section names
                    logger.warning("Heading detection failed on page %d: %s", page_index + 1, exc)

            if len(text) >= MIN_PAGE_CHARS:
                segments.append((text, page_index + 1, headings))
            if on_page:
                on_page(page_index + 1, total_pages)

    return _build_documents(segments, source, "pdf", PDF_HEADING_SCAN_LINES), used_ocr


def _load_plain(docs: List[Document], source: str, source_type: str) -> List[Document]:
    text = "\n\n".join(clean_text(d.page_content) for d in docs)
    return _build_documents([(text, None, [])], source, source_type, heading_scan_lines=None)


def load_document(
    file_path: str,
    source: Optional[str] = None,
    on_page: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[Document], bool]:
    """Load a supported file. Returns (chunks, used_ocr). Raises ValueError on bad input."""
    path = Path(file_path)
    source = source or path.name
    ext = path.suffix.lower()

    if ext == ".pdf":
        documents, used_ocr = load_pdf(file_path, source, on_page)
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
