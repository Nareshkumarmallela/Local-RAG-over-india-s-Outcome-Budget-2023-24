"""All tunable settings in one place. Every other module imports from here."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# ---- Paths ---------
DOCS_DIR = BASE_DIR / "docs"                       # Place to keep docs for RAG
PERSIST_DIR = str(BASE_DIR/"chroma_db")              # path to create vector database
LOG_DIR = BASE_DIR / "logs"

# --- Models -----------------------------------------------
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434"

# ---- indexing --------------------------------------------
COLLECTION = "my_docs"
CHUNK_SIZE = 1000                               # Character, not tokens
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 100                           # drop headers/footers shorter than this
BATCH = 100                                     # chunks per add_documents() call

# --- retrival ---------------------------------------------
K = 4                                           # chunks retrieved per question
MAX_DISTANCE = 0.80                             # cosine distance; lower = strict

# --- generation -------------------------------------------
NUM_CTX = 8192                                  # Context window
TEMPERATURE = 0                                 # only factual

REFUSAL = "I could not find that in the provided documents"

SYSTEM_PROMPT = f"""You answer questions using only the context provided below.

Rules:
- Use only the context. Do not use prior knowledge, even if you are confident.
- If the context does not contain the answer, reply exactly:
  "{REFUSAL}"
- Cite the numbered sources you used, like [1] or [2][3].
- Quote figures, dates and names exactly as they appear.
- Be concise. Three sentences unless the question needs more."""

CONDENSE_PROMPT = """Given the conversation so far and the user's latest message, \
rewrite that message as a standalone question that makes sense on its own. \
Resolve any pronouns and references to earlier turns. \
Do not answer it. Return only the rewritten question. \
If it already stands alone, return it unchanged."""

# --- logging ---------------------------------------------
LOG_TRANSCRIPTS = True