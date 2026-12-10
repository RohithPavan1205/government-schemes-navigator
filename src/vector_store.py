import logging
import sqlite3
from functools import lru_cache
from pathlib import Path

from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from src.embedding import get_embedding_model

logger = logging.getLogger(__name__)

COLLECTION_NAME = "government_schemes"
EXPECTED_COLLECTION_COUNT = 15_958
PERSIST_DIRECTORY = Path(__file__).resolve().parents[1] / "chroma_db"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
VECTOR_INDEX_FILES = (
    "data_level0.bin",
    "header.bin",
    "index_metadata.pickle",
    "length.bin",
    "link_lists.bin",
)


def _validate_persisted_files() -> None:
    database_path = PERSIST_DIRECTORY / "chroma.sqlite3"
    if not database_path.is_file():
        raise RuntimeError(
            f"ChromaDB is missing at {PERSIST_DIRECTORY}. "
            "Ensure the chroma_db files are present in the deployment."
        )

    with database_path.open("rb") as database_file:
        if database_file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            raise RuntimeError(
                "chroma.sqlite3 is a Git LFS pointer, not the database. "
                "Ensure Streamlit Cloud downloads the Git LFS objects."
            )

    try:
        with sqlite3.connect(
            f"{database_path.as_uri()}?mode=ro",
            uri=True,
        ) as connection:
            segment_ids = [
                row[0]
                for row in connection.execute(
                    """
                    SELECT segments.id
                    FROM segments
                    JOIN collections ON collections.id = segments.collection
                    WHERE collections.name = ? AND segments.scope = 'VECTOR'
                    """,
                    (COLLECTION_NAME,),
                )
            ]
    except sqlite3.Error as exc:
        raise RuntimeError(
            "The deployed chroma.sqlite3 file is unreadable. "
            "Ensure Streamlit Cloud downloads the Git LFS objects."
        ) from exc

    if not segment_ids:
        raise RuntimeError(
            f"The persisted {COLLECTION_NAME!r} collection has no vector index. "
            "The deployment must include the existing ChromaDB files."
        )

    expected_files = [database_path]
    expected_files.extend(
        PERSIST_DIRECTORY / segment_id / filename
        for segment_id in segment_ids
        for filename in VECTOR_INDEX_FILES
    )
    missing_files = []
    pointer_files = []

    for path in expected_files:
        if not path.is_file():
            missing_files.append(path.name)
            continue
        with path.open("rb") as data_file:
            if data_file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                pointer_files.append(path.name)

    if missing_files or pointer_files:
        details = []
        if missing_files:
            details.append(f"missing files: {', '.join(missing_files)}")
        if pointer_files:
            details.append(f"undownloaded LFS pointers: {', '.join(pointer_files)}")
        raise RuntimeError(
            "The deployed ChromaDB persistence files are incomplete ("
            + "; ".join(details)
            + "). Ensure all chroma_db/** Git LFS objects are downloaded."
        )


def create_vector_store(chunks):
    embeddings = get_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIRECTORY),
    )

    logger.info("Vector store created successfully")

    return vector_store


@lru_cache(maxsize=1)
def load_vector_store():
    _validate_persisted_files()
    embeddings = get_embedding_model()

    try:
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(PERSIST_DIRECTORY),
            create_collection_if_not_exists=False,
        )
        collection_count = vector_store._collection.count()
    except NotFoundError as exc:
        raise RuntimeError(
            f"The persisted ChromaDB collection {COLLECTION_NAME!r} was not found. "
            "The app will not create an empty replacement; ensure the existing "
            "Git LFS database is deployed."
        ) from exc

    if collection_count != EXPECTED_COLLECTION_COUNT:
        raise RuntimeError(
            f"The deployed ChromaDB collection {COLLECTION_NAME!r} contains "
            f"{collection_count:,} vectors; expected {EXPECTED_COLLECTION_COUNT:,}. "
            "The existing index was not loaded. Ensure Streamlit Cloud downloads "
            "all chroma_db/** Git LFS objects."
        )

    logger.info(
        "Existing vector store loaded: collection=%s count=%d",
        COLLECTION_NAME,
        collection_count,
    )

    return vector_store
