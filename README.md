# AskYourDocs

**Chat with your documents and get answers you can verify.** Upload a PDF, DOCX or TXT file, ask
questions in plain language, and get answers grounded only in that document, with citations to
the exact page and section.

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)

---

## Highlights

- **Measured, not guessed.** I built a hand-checked evaluation set and used it for every
  retrieval change. The right passage now reaches the model for **100%** of test questions
  (up from **78%**), and ranks first **81%** of the time (up from 65%).
- **Trustworthy answers.** Every claim cites its source (*"page 238 · Model Offline Evaluation >
  Invariance Tests"*), and the app says so when the document doesn't contain the answer.
- **Production-style retrieval.** Hybrid keyword + semantic search, a cross-encoder reranker, and
  chunking that follows the document's own headings.
- **Real chat.** Streamed answers and conversation memory, so follow-ups like *"how do we detect
  it?"* work.
- **Engineered for constraints.** Summarizes 300+ page books within Groq's free-tier rate limits,
  and the embeddings and reranking run locally.

## Results

Evaluated on *Designing Machine Learning Systems* (339 pages) with 37 questions whose answer pages
and key phrases I checked by hand. A hit means the retrieved chunk actually **contains** the
answer, not just that it comes from the right page.

| Retrieval setup | Hit@1 | Hit@6 | MRR |
|---|---|---|---|
| Vector search (starting point) | 64.9% | 78.4% | 0.705 |
| + Hybrid search (BM25 + vectors) | 64.9% | 97.3% | 0.765 |
| + Section-aware chunking | 62.2% | 100% | 0.760 |
| **+ Cross-encoder reranker (final)** | **81.1%** | **100%** | **0.882** |

*Hit@6 = the answer is among the 6 passages the LLM reads. MRR = how high it ranks (1.0 = always
first). Off-topic questions were refused 3/3 in every setup.*

**What each step fixed**
- **Hybrid search:** exact technical terms like "SMOTE" that semantic search alone misses.
- **Section-aware chunking:** headings that had been split from the paragraph explaining them.
- **Reranker:** put the best passage first far more often.

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[Clean text +<br/>detect chapters & headings]
    B --> C[Split at sections,<br/>prefix section path]
    C --> D[(Chroma vectors)]
    C --> E[(BM25 index)]
    Q[Question + chat history] --> R[Rewrite follow-up<br/>as standalone question]
    R --> D & E
    D & E --> F[Reciprocal Rank Fusion<br/>20 candidates]
    F --> G[Cross-encoder reranker<br/>top 6]
    G --> H[Groq LLM]
    H --> I[Streamed answer<br/>with citations]
```

**Key design decisions**
| Decision | Why |
|---|---|
| Hybrid search with rank fusion | Semantic search handles paraphrases and BM25 handles exact terms. Fusing by rank avoids tuning score scales. |
| Local cross-encoder reranker | The biggest jump in ranking quality (Hit@1 +19 pts), and it costs no API tokens. |
| Headings detected from PDF fonts | Chunks never mix sections, and citations name the exact section. |
| Only 2 heading levels in each chunk | The full path diluted ranking (measured: Hit@1 56.8% vs 62.2%). |
| One in-memory collection per upload | Fixes a bug where earlier documents leaked into answers about new ones. |
| Token-budgeted map-reduce summaries | Book summaries finish in about 3 seconds on the free tier instead of hitting rate limits. |

## Tech stack

**Python** · **LangChain** · **ChromaDB** · **Sentence-Transformers** (MiniLM embeddings,
bge-reranker) · **rank-bm25** · **Groq** (gpt-oss-20b) · **Streamlit** · **pdfplumber** +
**Tesseract OCR** · **pytest**

## Quick start

```bash
git clone https://github.com/Milan-pokharel/askyourdocs.git
cd askyourdocs
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your free Groq API key: https://console.groq.com/keys
streamlit run web_app.py      # or: python app.py path/to/file.pdf
```

Scanned PDFs also need OCR tools: `brew install tesseract poppler` (macOS) or
`sudo apt-get install tesseract-ocr poppler-utils` (Ubuntu). The first run downloads the
embedding and reranker models (about 1.2 GB).

## Testing and evaluation

```bash
pip install -r requirements-dev.txt
pytest                                                    # 26 offline tests, no API key needed
python -m eval.run_eval "designing-ml-systems.pdf" --refusals   # retrieval benchmark
```

Each evaluation run is saved to `eval/results/`. You can compare setups with
`RETRIEVAL_MODE=mmr`, `USE_RERANKER=false` or `RERANKER_MODEL=...`.

## Project structure

```
src/
  loaders/pdf_loader.py    text extraction, OCR fallback, heading detection, chunking
  ingestion/ingest.py      embeddings into an isolated Chroma collection
  retrieval/hybrid.py      BM25 + vector search with Reciprocal Rank Fusion
  retrieval/reranker.py    cross-encoder reranking
  retrieval/qa_chain.py    follow-up rewriting, cited answers, summaries
  retrieval/router.py      question vs. summary routing
  config.py                all tunable settings
web_app.py / app.py        Streamlit chat UI / command-line chat
eval/                      benchmark questions, scoring script, saved results
tests/                     unit tests (fake LLM and embeddings, run offline)
```

## Limitations and next steps

- One document at a time, held in memory. **Next:** multi-document support with a persistent store.
- The test questions use the book's own wording, so real user questions are likely harder.
  **Next:** add real-user questions and answer-level scoring with an LLM judge.
- The reranker adds about 0.7 seconds per question. A faster MiniLM reranker is one setting away.
- **Next:** CI with GitHub Actions and a hosted demo.
