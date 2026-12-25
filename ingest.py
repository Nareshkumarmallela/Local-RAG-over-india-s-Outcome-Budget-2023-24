"""Build the vector store from docs/. Run once, and again when docs/ changes.

    python ingest.py            # add or update
    python ingest.py --reset    # delete the store and rebuild from scratch
"""
import argparse
import hashlib
import logging
import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import(
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from core import get_embeddings
from logging_setup import setup_logging

log = logging.getLogger(__name__)


def make_loader(path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path))
    if suffix in {".txt",".md"}:
        return TextLoader(str(path),encoding = "utf-8")
    if suffix == ".docx":
        return Docx2txtLoader(str(path))
    return None


def load_documents():
    documents = []
    for path in sorted(config.DOCS_DIR.rglob("*")):
        if not path.is_file():
            continue

        loader = make_loader(path)
        if loader is None:
            log.debug("Skipping unsupported file %s",path.name)
            continue

        try:
            loaded = loader.load()
        except Exception:
            log.warning("Cloud not load %s", path.name, exc_info=True)
            continue

        empty = sum(1 for d in loaded if not d.page_content.strip())
        if empty == len(loaded):
            log.warning("%s produced no text - is it a scanned PDF?", path.name)

        for document in loaded:
            document.metadata["source"] = path.name

        documents.extend(loaded)
        log.info("Loaded %s (%d parts)", path.name, len(loaded))
    return documents


def split(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = config.CHUNK_SIZE,
        chunk_overlap = config.CHUNK_OVERLAP,
        separators = ["\n\n","\n",". ",""],
        add_start_index = True,
    )
    chunks = splitter.split_documents(documents)
    kept = [c for c in chunks if len(c.page_content.strip())>=config.MIN_CHUNK_CHARS]
    log.info("Split into %d chunks, kept %d after dropping tiny ones",
             len(chunks),len(kept))
    return kept

def chunk_ids(chunks):
    """Deterministic ids so re-running the ingest overwrites instead of duplicating."""
    return [
        hashlib.sha256(
            f"{c.metadata.get('source','')}:{c.metadata.get('start_index', 0)}"
            f":{c.page_content}".encode("utf-8")
        ).hexdigest()
        for c in chunks
    ]

def main():
    parser = argparse.ArgumentParser(description="Build the RAG vector store.")
    parser.add_argument("--reset", action= "store_true",
                        help="delete the existing store first")
    args = parser.parse_args()

    setup_logging()
    started = time.perf_counter()

    if args.reset and Path(config.PERSIST_DIR).exists():
        shutil.rmtree(config.PERSIST_DIR)
        log.info("Deleted %s", config.PERSIST_DIR)

    if not config.DOCS_DIR.exists():
        config.DOCS_DIR.mkdir(parents=True)
        log.error("Created %s - put some documents in it and run again",
                  config.DOCS_DIR)
        return
    log.info("Loading documents from %s", config.DOCS_DIR)
    documents = load_documents()
    if not documents:
        log.error("No readable documents in %s - nothing to do", config.DOCS_DIR)
        return
    log.info("Loaded %d documents", len(documents))

    chunks = split(documents)
    if not chunks:
        log.error("Every chunk was shorter than MIN_CHUNK_CHARS - check you documents")
        return

    store = Chroma(
        collection_name = config.COLLECTION,
        embedding_function = get_embeddings(),
        persist_directory = config.PERSIST_DIR,
        collection_metadata = {"hnsw:space": "cosine"},
    )

    log.info("Embedding and indexing %d chunks (this is the slow part)", len(chunks))
    ids = chunk_ids(chunks)

    for start in range(0, len(chunks), config.BATCH):
        batch = chunks[start:start + config.BATCH]
        batch_started = time.perf_counter()
        try:
            store.add_documents(documents= batch, ids = ids[start:start + config.BATCH])

        except Exception:
            log.exception("Batch starting at %d failed", start)
            raise

        done = min(start + config.BATCH, len(chunks))
        rate = len(batch) / max(time.perf_counter() - batch_started, 1e-6)
        log.info("Indexed %d/%d (%.1f chunks/s)", done, len(chunks), rate)

    total = store._collection.count()
    log.info("Done: collection holds %d chunks (%1fs total)",
             total, time.perf_counter() - started)

if __name__ == "__main__":
    main()