import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.vector_store as vector_store


class LoadVectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.persist_directory = Path(self.temporary_directory.name) / "chroma_db"
        self.persist_directory.mkdir()
        self._create_persisted_files()

        patcher = patch.object(
            vector_store,
            "PERSIST_DIRECTORY",
            self.persist_directory,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(vector_store.load_vector_store.cache_clear)
        vector_store.load_vector_store.cache_clear()

    def _create_persisted_files(self) -> None:
        database_path = self.persist_directory / "chroma.sqlite3"
        with sqlite3.connect(database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
                CREATE TABLE segments (
                    id TEXT PRIMARY KEY,
                    scope TEXT,
                    collection TEXT
                );
                INSERT INTO collections VALUES ('collection-id', 'government_schemes');
                INSERT INTO segments VALUES ('segment-id', 'VECTOR', 'collection-id');
                """
            )

        segment_directory = self.persist_directory / "segment-id"
        segment_directory.mkdir()
        for filename in vector_store.VECTOR_INDEX_FILES:
            (segment_directory / filename).write_bytes(b"index")

    def test_empty_collection_is_rejected_without_creating_a_collection(self) -> None:
        class EmptyCollection:
            def count(self) -> int:
                return 0

        def create_empty_store(**kwargs):
            self.assertFalse(kwargs["create_collection_if_not_exists"])
            return type(
                "EmptyStore",
                (),
                {"_collection": EmptyCollection()},
            )()

        with (
            patch.object(vector_store, "get_embedding_model", return_value=object()),
            patch.object(vector_store, "Chroma", side_effect=create_empty_store),
        ):
            with self.assertRaisesRegex(RuntimeError, "contains 0 vectors"):
                vector_store.load_vector_store()

    def test_lfs_pointer_is_rejected_with_download_guidance(self) -> None:
        database_path = self.persist_directory / "chroma.sqlite3"
        database_path.write_bytes(
            vector_store.LFS_POINTER_PREFIX + b"\noid sha256:placeholder\n"
        )

        with self.assertRaisesRegex(RuntimeError, "Git LFS pointer"):
            vector_store._validate_persisted_files()


if __name__ == "__main__":
    unittest.main()
