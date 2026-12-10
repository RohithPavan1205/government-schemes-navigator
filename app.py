import json
import logging
import os
import sqlite3
from pathlib import Path

import streamlit as st
from openai import OpenAIError

from src.rag import ask_question
from src.vector_store import load_vector_store


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def log_chroma_diagnostics() -> None:
    database_path = Path("./chroma_db/chroma.sqlite3")
    collection_exists = False

    if database_path.is_file():
        database_uri = f"file:{database_path.resolve()}?mode=ro"
        with sqlite3.connect(database_uri, uri=True) as connection:
            collection_exists = connection.execute(
                "SELECT 1 FROM collections WHERE name = ?",
                ("government_schemes",),
            ).fetchone() is not None

    if collection_exists:
        vector_store = load_vector_store()
        collection_count = vector_store._collection.count()
    else:
        vector_store = None
        collection_count = 0

    logger.info(
        "CHROMA_DIAGNOSTICS collection_exists=%s collection_count=%d",
        collection_exists,
        collection_count,
    )

    for query in ("PMSS", "Atal Pension Yojana"):
        results = (
            vector_store.similarity_search(query, k=3)
            if vector_store is not None
            else []
        )
        output = [
            {
                "filename": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "snippet": document.page_content[:200],
            }
            for document in results
        ]
        logger.info(
            "CHROMA_DIAGNOSTICS query=%s results=%s",
            query,
            json.dumps(output, ensure_ascii=True),
        )


if os.getenv("CHROMA_DIAGNOSTICS_ENABLED") == "1":
    log_chroma_diagnostics()


st.set_page_config(
    page_title="Government Schemes Navigator",
    layout="centered",
)

st.title("Government Schemes Navigator")
st.caption(
    "Ask questions about scheme eligibility, benefits, documents, and "
    "application steps. Answers are grounded in the indexed scheme PDFs."
)

with st.sidebar:
    st.subheader("About this project")
    st.write(
        "A retrieval-augmented assistant that searches government scheme "
        "documents and shows the PDF pages used for each answer."
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources: list[dict[str, str | int]]) -> None:
    if not sources:
        return

    seen_sources = set()
    with st.expander("Sources"):
        for source in sources:
            identity = (source["filename"], source["page"])
            if identity in seen_sources:
                continue
            seen_sources.add(identity)
            st.markdown(
                f"[Context {source['context_id']}] "
                f"**{source['filename']}** — page {source['page']}"
            )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))

if prompt := st.chat_input("Ask about a government scheme"):
    prior_messages = st.session_state.messages[-4:]
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching scheme documents and preparing an answer..."):
            try:
                answer, sources = ask_question(prompt, history=prior_messages)
            except (OpenAIError, ValueError, FileNotFoundError, RuntimeError) as exc:
                logger.exception("Could not answer the user's question")
                st.error(f"Could not answer this question: {exc}")
            else:
                st.markdown(answer)
                show_sources(sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )
