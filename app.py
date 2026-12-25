"""Streamlit chat UI.

    streamlit run app.py
"""
import logging

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import config
from core import (
    condense,
    count_chunks,
    format_docs,
    get_answer_chain,
    get_store,
    label,
    retrieve,
)
from logging_setup import setup_logging
from query_log import log_query

log = logging.getLogger(__name__)

st.set_page_config(page_title = "Budget allocation 2023-24 Agent", page_icon = "📚", layout = "centered")
st.title('Budget allocation 2023-24 Agent')
st.caption(f"{config.CHAT_MODEL} + ChromaDB,running entirely on this machine")

@st.cache_resource
def warm_up():
    """Runs once per server, not once per interaction."""
    setup_logging()
    log.info("Starting app")
    get_store()
    get_answer_chain()
    return count_chunks()

total_chunks = warm_up()

with st.sidebar:
    st.subheader("Retrieval")
    k = st.slider("Chunks to retrieve (k)", 1, 10, config.K)
    max_distance = st.slider("Max_distance", 0.0,1.5, config.MAX_DISTANCE)
    show_chunks = st.checkbox("Show retrived text", value = False)
    st.caption(f"{total_chunks} chunks indexed")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if total_chunks == 0:
        st.warning("The collection is empty. Run `python ingest.py` first.")
        st.stop()
if "messages" not in st.session_state:
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask me something about the budget")

if question:
    st.session_state.messages.append({"role":"user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        history = [
            HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
            for m in st.session_state.messages[:-1]
        ]

        search_query = question
        if history:
            with st.spinner("Understanding the question.."):
                search_query = condense(question, history)
            if search_query != question:
                st.caption(f"Searching for: {search_query}")

        with st.spinner("Searching your documents...."):
            kept, scored, retrieval_seconds = retrieve(search_query, k, max_distance)

        if not kept:
            answer = config.REFUSAL
            st.markdown(answer)
            log_query(question, search_query, scored,answer,
                        {"retrieval": retrieval_seconds})
        else:
            documents = [document for document, _ in kept]
            answer = st.write_stream(
                get_answer_chain().stream({
                    "context": format_docs(documents),
                    "question": search_query,
                })
            )
            log_query(question, search_query,kept, answer,
                        {"retrieval": retrieval_seconds})

            with st.expander(f"Sources ({len(kept)})"):
                for index, (document, score) in enumerate(kept, start=1):
                    st.markdown(f"**{label(document,index)}** — distance {score:.3f}")
                    if show_chunks:
                        st.text(document.page_content[:800])

    st.session_state.messages.append({"role": "assistant", "content": answer})
