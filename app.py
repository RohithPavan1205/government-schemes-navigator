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


def show_sources(sources: list[dict[str, str | int | bool]]) -> None:
    if not sources:
        return

    pdf_sources = [
        source for source in sources if source.get("source_type", "pdf") == "pdf"
    ]
    web_sources = [
        source for source in sources if source.get("source_type") == "web"
    ]
    with st.expander("Sources"):
        if pdf_sources:
            st.markdown("**PDF sources**")
            seen_sources = set()
            for source in pdf_sources:
                identity = (source["filename"], source["page"])
                if identity in seen_sources:
                    continue
                seen_sources.add(identity)
                st.write(
                    f"[PDF {source['context_id']}] "
                    f"{source['filename']} — page {source['page']}"
                )

        if web_sources:
            st.markdown("**Web sources**")
            for source in web_sources:
                st.link_button(
                    f"[WEB {source['context_id']}] {source['title']}",
                    str(source["url"]),
                )
                if source.get("published_date"):
                    st.caption(f"Published: {source['published_date']}")
                if source["official"]:
                    st.caption("Official government source")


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
