import hashlib
import logging
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from groq import RateLimitError

from src.config import USE_RERANKER, require_groq_key
from src.embeddings.embedding_model import get_embedding_model
from src.ingestion.ingest import discard_vectorstore, ingest_document
from src.retrieval.qa_chain import (
    ask,
    cited_sources,
    list_chapters,
    source_label,
    summarize,
)
from src.retrieval.reranker import get_reranker
from src.retrieval.router import route_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("web_app")

st.set_page_config(page_title="AskYourDocs", page_icon="📘", layout="wide")
st.title("📘 AskYourDocs")
st.caption("Retrieval-augmented question answering over your documents")

try:
    require_groq_key()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

DEFAULTS = {
    "vectordb": None,
    "doc_hash": None,
    "doc_name": None,
    "used_ocr": False,
    "chapters": {},
    "failed_hash": None,  # don't retry a file that already failed on every rerun
    "messages": [],  # {"role", "content", "sources": [{"n", "label", "text"}]}
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def warm_models():
    """Load the embedding model and reranker once per server, not on the first question."""
    get_embedding_model()
    if USE_RERANKER:
        get_reranker()


def ingest_upload(uploaded_file) -> None:
    data = uploaded_file.getvalue()
    doc_hash = hashlib.sha256(data).hexdigest()
    if doc_hash in (st.session_state.doc_hash, st.session_state.failed_hash):
        return  # same file as before (Streamlit reruns on every interaction)

    warm_models()
    discard_vectorstore(st.session_state.vectordb)
    st.session_state.update(vectordb=None, doc_hash=None, doc_name=None, chapters={}, messages=[])

    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    bar = st.progress(0.0, text="0% · Starting")

    def show_progress(fraction: float, message: str) -> None:
        bar.progress(min(fraction, 1.0), text=f"{int(fraction * 100)}% · {message}")

    try:
        vectordb, used_ocr = ingest_document(
            tmp_path, source=uploaded_file.name, on_progress=show_progress
        )
        time.sleep(0.5)  # let the full bar be seen before "Ready" replaces it
    except Exception:
        st.session_state.failed_hash = doc_hash
        raise
    finally:
        bar.empty()
        os.unlink(tmp_path)

    st.session_state.update(
        vectordb=vectordb,
        doc_hash=doc_hash,
        doc_name=uploaded_file.name,
        used_ocr=used_ocr,
        chapters=list_chapters(vectordb),
    )


def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for src in sources:
            st.markdown(f"**[{src['n']}]** · {src['label']}")
            st.caption(src["text"])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📂 Document")
    uploaded_file = st.file_uploader("Upload a PDF, DOCX or TXT file", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        try:
            ingest_upload(uploaded_file)
        except ValueError as exc:  # unsupported / empty / unreadable document
            st.error(str(exc))
        except Exception as exc:
            logger.exception("Ingestion failed")
            st.error(f"Could not process this document: {exc}")

    if st.session_state.vectordb is not None:
        st.success(f"Ready: {st.session_state.doc_name}")
        if st.session_state.used_ocr:
            st.warning("OCR was used for some pages. Answers from those pages may be less accurate.")
        if st.session_state.chapters:
            with st.expander(f"Detected chapters ({len(st.session_state.chapters)})"):
                for num, title in sorted(st.session_state.chapters.items()):
                    st.write(title or f"Chapter {num}")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption(
        "Tips: ask follow-up questions naturally. Say **\"summarize the document\"** or "
        "**\"summarize chapter 3\"** for a summary."
    )

# ------------------------------------------------------------------ chat
if st.session_state.vectordb is None:
    st.info("Upload a document in the sidebar to start.")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources"))

prompt = st.chat_input("Ask a question, or ask for a summary")
if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []
        try:
            route = route_query(prompt)
            if route.is_summary:
                with st.spinner("Summarizing (this can take a moment for long documents)..."):
                    answer = summarize(st.session_state.vectordb, route.chapter_num)
                st.markdown(answer)
            else:
                with st.spinner("Searching the document..."):
                    result = ask(st.session_state.vectordb, prompt, history)
                answer = st.write_stream(result.tokens)
                sources = [
                    {"n": n, "label": source_label(doc), "text": doc.page_content}
                    for n, doc in cited_sources(answer, result.docs)
                ]
                render_sources(sources)
        except RateLimitError:
            answer = "⚠️ The Groq rate limit was reached. Please wait about a minute and try again."
            st.warning(answer)
        except Exception as exc:
            logger.exception("Answering failed")
            answer = f"⚠️ Something went wrong while answering: {exc}"
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
