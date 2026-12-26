"""Decide whether a user message is a summary request or a normal question."""

import re
from dataclasses import dataclass
from typing import Optional

from src.utils.text_utils import parse_number

_SUMMARY_RE = re.compile(
    r"\b(summar(y|ies|ize|ise|izing|ising)|overview|tl;?dr|"
    r"key (points|ideas|takeaways|concepts))\b",
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(r"\bchapter\s+(\d+|[ivxlcdm]+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Route:
    is_summary: bool
    chapter_num: Optional[int] = None


def route_query(query: str) -> Route:
    """Only explicit summary wording triggers summarization.

    Mentioning a chapter alone ("what does chapter 3 say about caching?") is a normal
    question and goes to retrieval.
    """
    if not _SUMMARY_RE.search(query):
        return Route(is_summary=False)

    chapter_num = None
    match = _CHAPTER_RE.search(query)
    if match:
        chapter_num = parse_number(match.group(1))
    return Route(is_summary=True, chapter_num=chapter_num)
