import streamlit as st
import os
import re

from src.ingestion.ingest import ingest_document
from src.retrieval.qa_chain import create_rag_chain, summarize_by_metadata
from src.utils.file_utils import clear_previous_data
from src.config import UPLOAD_DIR

os.environ["TOKENIZERS_PARALLELISM"] = "false"

st.title("📘 AskYourDocs : Retrieval-Augmented QA for Documents")


if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "used_ocr" not in st.session_state:
    st.session_state.used_ocr = False


def is_summary_query(query: str) -> bool:
    q = query.lower()
    return any(
        kw in q for kw in [
            "summarize",
            "summary",
            "key points",
            "overview",
            "chapter"
        ]
    )


def extract_chapter(query: str) -> str | None:
    match = re.search(r"chapter\s+(\d+)", query.lower())
    if match:
        return f"Chapter {match.group(1)}"
    return None


with st.sidebar:
    st.header("📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Upload document",
        type=["pdf", "docx", "txt"]
    )

    if st.session_state.used_ocr:
        st.warning(
            "⚠️ OCR was used for this document.\n"
            "Answers may be less accurate."
        )


if uploaded_file and uploaded_file.name != st.session_state.doc_name:
    st.session_state.vectordb = None
    st.session_state.rag_chain = None
    st.session_state.used_ocr = False

    clear_previous_data()
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("📖 Ingesting document..."):
        vectordb, used_ocr = ingest_document(file_path)
        st.session_state.vectordb = vectordb
        st.session_state.used_ocr = used_ocr

    with st.spinner("⚙️ Building RAG chain..."):
        st.session_state.rag_chain = create_rag_chain(vectordb)

    st.session_state.doc_name = uploaded_file.name
    st.sidebar.success("Ready to ask questions!")


if st.session_state.vectordb:
    query = st.text_area(
        "Ask a question",
        placeholder="Ask a question or request a summary"
    )

    if st.button("Ask"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                if is_summary_query(query):
                    chapter = extract_chapter(query)
                    answer = summarize_by_metadata(
                        st.session_state.vectordb,
                        chapter
                    )
                else:
                    answer = st.session_state.rag_chain.invoke(query)

                st.write(answer)


