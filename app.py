import logging

import streamlit as st
from chromadb.errors import ChromaError
from openai import OpenAIError

from src.rag import ask_question
from src.vector_store import load_vector_store


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Government Schemes Navigator",
    layout="centered",
)

try:
    load_vector_store()
except (ChromaError, FileNotFoundError, RuntimeError) as exc:
    logger.exception("Could not load the persisted ChromaDB collection")
    st.error(f"Deployment error: {exc}")
    st.stop()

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
            except (
                ChromaError,
                OpenAIError,
                ValueError,
                FileNotFoundError,
                RuntimeError,
            ) as exc:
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
