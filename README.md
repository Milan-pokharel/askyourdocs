

# AskYourDocs
### Retrieval-Augmented Question Answering for Documents


AskYourDocs is a document-based Question Answering system that allows users to upload files (PDF, DOCX, TXT) and ask natural language questions.
The system uses Retrieval-Augmented Generation (RAG) to ensure answers are generated strictly from the uploaded document, minimizing hallucinations.



# Problem Statement

Large documents contain valuable information, but extracting specific answers manually is time-consuming.
Generic chatbots often hallucinate or provide responses not grounded in source material.

AskYourDocs solves this by answering questions only from the document content.



# Key Features

- Upload PDF, DOCX, or TXT files (scanned PDFs are read with OCR)

- **Chat interface** with streamed answers and memory of the conversation, so follow-ups like "how can we detect it?" work

- **Source citations**: every answer cites numbered passages; open "Sources" to see the page, chapter and exact text used

- **Summaries** of the whole document or a single chapter ("summarize chapter 3")

- Chapter-aware chunking: chunks never span two chapters, and each one keeps its page number

- Refuses to answer when the document doesn't contain the answer

- No document data leaves your machine except the passages sent to the LLM (Chroma telemetry is disabled)



# System Architecture

```
Document → clean text → chapter-aware chunking (page + chapter metadata)
        → embeddings (all-MiniLM-L6-v2) → in-memory Chroma collection (one per upload)

Question → rewrite follow-up using chat history → MMR retrieval (top 6 of 20)
        → numbered passages → Groq LLM → streamed answer with [n] citations

"Summarize ..." → chapter filter → evenly sampled chunks → parallel map → reduce
```

| Module | Responsibility |
|---|---|
| `src/loaders/pdf_loader.py` | Read PDF/DOCX/TXT, OCR fallback, cleaning, chapter detection, chunking |
| `src/ingestion/ingest.py` | Embed chunks into an isolated Chroma collection |
| `src/retrieval/qa_chain.py` | Question rewriting, retrieval, cited answers, summaries |
| `src/retrieval/router.py` | Decide between "question" and "summary" |
| `src/config.py` | Every tunable setting (models, chunk size, top-k, summary budget) |
| `web_app.py` / `app.py` | Streamlit chat UI / command-line chat |



# Why AskYourDocs?

 Unlike generic chatbots, AskYourDocs:

 - Responds only using retrieved document context

 - Handles large documents efficiently

 - Demonstrates a clean, tested RAG pipeline

 - Shows exactly which passages each answer is based on


# Use Cases

- Academic study materials

- Technical documentation

- Learning and experimenting with modern LLM workflows

- Internal knowledge assistants



# Tech Stack

- Python

- Streamlit

- LangChain

- ChromaDB

- Groq LLM (default `openai/gpt-oss-20b`)

- Sentence-Transformers embeddings

- pdfplumber + Tesseract OCR



# Installation & Setup

### Step 1: Clone the repository
```bash
git clone <your-repo-url> askyourdocs
cd askyourdocs
```

### Step 2: Install dependencies
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

OCR for scanned PDFs also needs two system packages:
```bash
brew install tesseract poppler                     # macOS
sudo apt-get install tesseract-ocr poppler-utils   # Ubuntu/Debian
```

### Step 3: Configure environment variables
```bash
cp .env.example .env
```

Add your [Groq API key](https://console.groq.com/keys) inside the `.env` file. Optionally set
`LLM_MODEL` (e.g. `openai/gpt-oss-120b` for better answers).

### Step 4: Run the application
```bash
streamlit run web_app.py        # web chat
python app.py path/to/file.pdf  # command-line chat
```

### Run the tests
```bash
pip install -r requirements-dev.txt
pytest
```
The tests use fake embeddings and a fake LLM, so they run offline without an API key.



# Example Questions

What is this document about?

Explain the main concept in simple terms.

How can we detect it?   ← follow-up, uses the previous question

Summarize chapter 3.

Give me an overview of the document.



# Current Limitations

- One document at a time, kept in memory (re-indexed after a restart)

- On Groq's free tier (8,000 tokens/minute), long-document summaries are built from an evenly
  spaced sample of the text; raise `SUMMARY_MAX_INPUT_CHARS` on a paid tier for full coverage

- Chapter detection relies on headings like "Chapter 3" / "CHAPTER III"



# Future Improvements

- Multi-document and folder-level support

- Hybrid search (BM25 + vectors) and cross-encoder reranking

- Evaluation set with retrieval hit-rate and faithfulness metrics

- Persistent vector store and Docker deployment



#  License

This project is intended for educational and experimental use.