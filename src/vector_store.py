import logging
from functools import lru_cache

from langchain_chroma import Chroma
from src.embedding import get_embedding_model

logger = logging.getLogger(__name__)


def create_vector_store(chunks):
    embeddings = get_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="government_schemes",
        persist_directory="./chroma_db"
    )

    logger.info("Vector store created successfully")

    return vector_store


@lru_cache(maxsize=1)
def load_vector_store():
    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name="government_schemes",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    logger.info("Existing vector store loaded")

    return vector_store