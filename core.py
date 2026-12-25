"""Store, models, chains and ask(). Imported by ask.py, app.py and evaluate.py."""
import logging
import time

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config
from query_log import log_query

log = logging.getLogger(__name__)

_store = None
_llm = None
_answer_chain = None
_condense_chain = None


# --- building blocks -----------------------------------------

def get_embeddings():
    return OllamaEmbeddings(model = config.EMBED_MODEL, base_url = config.OLLAMA_URL)

def get_store():
    """ Open the Chroma collection written by ingest.py Embeds nothing."""
    global _store
    if _store is None:
        _store = Chroma(
            collection_name = config.COLLECTION,
            embedding_function = get_embeddings(),
            persist_directory = config.PERSIST_DIR
        )
        log.info("Opened collection %r with %d chunks",
                 config.COLLECTION, count_chunks(_store))
    return _store

def count_chunks(store = None):
    try:
        return (store or get_store())._collection.count()
    except Exception:
        log.warning("Could not count chunks", exc_info=True)
        return 0

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model = config.CHAT_MODEL,
            temperature = config.TEMPERATURE,
            num_ctx = config.NUM_CTX,
            base_url = config.OLLAMA_URL
        )
    return _llm

def get_answer_chain():
    global _answer_chain
    if _answer_chain is None:
        prompt = ChatPromptTemplate.from_messages([
            ("system", config.SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion: {question}\n\n"
                        "Answer using only the context above."),
        ])
        _answer_chain = prompt | get_llm() | StrOutputParser()
    return _answer_chain

def get_condense_chain():
    """Rewrite a follow-up question into standalone one"""
    global _condense_chain
    if _condense_chain is None:
        prompt = ChatPromptTemplate.from_messages([
            ("system", config.CONDENSE_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        _condense_chain = prompt | get_llm() | StrOutputParser()
    return _condense_chain

# --- formatting --------------------------------------------------
def label(document,index):
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page")
    return f"[{index}] {source}" + (f", page {page + 1}" if page is not None else "")

def format_docs(documents):
    return "\n\n---\n\n".join(
        f"{label(document,index)}\n{document.page_content}"
        for index, document in enumerate(documents, start=1)
    )

#--- retrival + answer --------------------------------------------

def retrieve(question, k = None, max_distance = None):
    """Return (kept, scored): kept is scored filtered by the distance threshold."""
    k = config.K if k is None else k
    max_distance = config.MAX_DISTANCE if max_distance is None else max_distance

    started = time.perf_counter()
    scored = get_store().similarity_search_with_score(question, k= k)
    elapsed = time.perf_counter() - started

    kept = [(document, score) for document, score in scored if score <= max_distance]
    log.info("Retrieved %d/%d within distance %.2f in %.2fs",
             len(kept), len(scored), max_distance, elapsed)
    for index, (document, score) in enumerate(scored,start=1):
        log.debug(" [%d] %.4f %s", index, score, document.metadata.get("source"))

    return kept, scored, elapsed

def ask(question, k= None, max_distance = None, search_query=None):
    """Answer one question. Return (answer, kept) where kept is [(doc, distance)]."""
    search_query = search_query or question
    timings = {}

    kept, scored, timings["retrieval"] = retrieve(search_query, k, max_distance)

    if not kept:
        log.warning("Nothing under the distance threshold for %r", search_query)
        log_query(question, search_query, scored,config.REFUSAL, timings)
        return config.REFUSAL, []
    started = time.perf_counter()
    answer = get_answer_chain().invoke({
        "context": format_docs([document for document,_ in kept]),
        "question": search_query,
    })
    timings["generation"] = time.perf_counter() - started
    log.info("Generated %d chars in %2fs", len(answer), timings["generation"])

    log_query(question, search_query, kept, answer, timings)
    return answer, kept

def condense(question, history):
    """history: list of HumanMessage / AIMessage. Returns a standalone question."""
    if not history:
        return question
    try:
        rewritten = get_condense_chain().invoke(
            {"history": history[-6:], "question": question}
        ).strip()
        if rewritten and rewritten != question:
            log.info("Rewrote %r as %r", question, rewritten)
        return rewritten or question
    except Exception:
        log.warning("Codense failed, using the original question", exc_info=True)
        return question