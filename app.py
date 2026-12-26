"""Command-line version of AskYourDocs: index one document, then chat with it."""

import logging
import os
import sys

from groq import RateLimitError

from src.config import require_groq_key
from src.ingestion.ingest import ingest_document
from src.retrieval.qa_chain import ask, cited_sources, source_label, summarize
from src.retrieval.router import route_query

SUPPORTED = (".pdf", ".docx", ".txt")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    print("📘 AskYourDocs (CLI)")

    try:
        require_groq_key()
    except RuntimeError as exc:
        print(f"❌ {exc}")
        sys.exit(1)

    path = (sys.argv[1] if len(sys.argv) > 1 else input("Path to a PDF, DOCX or TXT file: ")).strip()
    if not os.path.isfile(path):
        print("❌ File not found")
        sys.exit(1)
    if not path.lower().endswith(SUPPORTED):
        print(f"❌ Supported file types: {', '.join(SUPPORTED)}")
        sys.exit(1)

    print("⏳ Indexing document...")
    try:
        vectordb, used_ocr = ingest_document(path)
    except Exception as exc:
        print(f"❌ Error during ingestion: {exc}")
        sys.exit(1)

    if used_ocr:
        print("⚠️  OCR was used for some pages; answers from them may be less accurate.")
    print("✅ Ready! Ask questions, say 'summarize chapter 2', or type 'exit'.\n")

    history = []
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        print("\nAssistant: ", end="", flush=True)
        try:
            route = route_query(query)
            if route.is_summary:
                answer = summarize(vectordb, route.chapter_num)
                print(answer)
            else:
                result = ask(vectordb, query, history)
                parts = []
                for token in result.tokens:
                    parts.append(token)
                    print(token, end="", flush=True)
                answer = "".join(parts)
                print()
                sources = cited_sources(answer, result.docs)
                if sources:
                    print("\nSources:")
                    for n, doc in sources:
                        print(f"  [{n}] {source_label(doc)}")
        except RateLimitError:
            print("⚠️  Groq rate limit reached. Wait about a minute and try again.")
            continue
        except Exception as exc:
            print(f"❌ Error generating answer: {exc}")
            continue

        print()
        history += [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
