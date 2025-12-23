
# Paths
UPLOAD_DIR = "data/uploads"
VECTOR_DB_DIR = "vector_store/current"

# Chunking
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 250 #(20 to 30 % of chunk size)

# Models:
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"
TOP_K: int = 3 