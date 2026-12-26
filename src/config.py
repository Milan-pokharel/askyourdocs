"""Central configuration. Every tunable value lives here; nothing else hardcodes them."""

import os

from dotenv import load_dotenv

load_dotenv()

# Keep the "no data leaves your machine except LLM calls" promise: Chroma sends
# anonymous usage telemetry unless this is turned off.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
# Avoid HuggingFace tokenizers fork warnings/deadlocks (LLM batch calls use threads).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Chunking
# all-MiniLM-L6-v2 embeds at most 256 tokens (~1000 characters of English);
# anything past that is silently ignored, so chunks must stay below it.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Models
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Groq retired the Llama 3.x models; run `python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"`
# to see what your key can use. openai/gpt-oss-120b gives better answers, a little slower.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE = 0.1
# gpt-oss models reason before answering; "low" keeps latency down for document Q&A.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

# Retrieval
# "hybrid": BM25 keyword search + vector search, merged with Reciprocal Rank Fusion.
# "mmr":    vector search only, re-ordered for diversity (the original setup).
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
TOP_K = 6     # chunks given to the LLM
FETCH_K = 20  # candidates taken from each search before merging/re-ordering
RRF_K = 60    # Reciprocal Rank Fusion constant (60 is the standard value)

# Reranking: a local cross-encoder re-orders RERANK_CANDIDATES hybrid results, keeps TOP_K.
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() in ("1", "true", "yes")
# bge-reranker-base (~1.1 GB download, ~0.7 s/question on Apple Silicon) scored best in the
# eval. cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB, ~0.13 s) is the faster alternative.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES = 20

# Conversation: how many past messages are used to rewrite a follow-up question
HISTORY_TURNS = 6

# Summarization (map-reduce)
# Groq's free tier allows ~8,000 tokens/minute. 16,000 characters is ~4,000 tokens of input,
# which keeps a whole-book summary to about a minute. Raise it on a paid tier for more coverage.
SUMMARY_MAX_INPUT_CHARS = int(os.getenv("SUMMARY_MAX_INPUT_CHARS", "16000"))
SUMMARY_GROUP_CHARS = 6000   # chunks are merged into groups of this size before the map step
SUMMARY_MAX_CONCURRENCY = 2  # parallel LLM calls; keep low for Groq free-tier rate limits
SUMMARY_MIN_CHARS = 500      # below this there is too little text to summarize reliably


def require_groq_key() -> None:
    """Fail early with a readable message instead of a stack trace deep inside the chain."""
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
