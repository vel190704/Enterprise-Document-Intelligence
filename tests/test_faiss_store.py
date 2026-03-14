"""
FAISS vector store tests for Enterprise Document Intelligence.

Tests the FAISSStore class for add, search, delete, persistence,
and document listing functionality using temporary directories
to isolate test state from production data.
"""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import faiss
import numpy as np
import pytest

from src.vectorstore.faiss_store import FAISSStore, FAISS_INDEX_FILE, METADATA_FILE


@pytest.fixture(autouse=True)
def reset_faiss_singleton():
    """
    Reset the FAISSStore singleton before each test.

    Ensures test isolation by clearing the singleton instance so each
    test gets a fresh FAISSStore.

    Yields:
        Control to the test, then resets the singleton after completion.
    """
    FAISSStore._instance = None
    FAISSStore._lock.__init__()
    yield
    FAISSStore._instance = None


@pytest.fixture
def temp_index_dir() -> Path:
    """
    Create a temporary directory for FAISS index persistence.

    Yields:
        Path to the temp directory, cleaned up after the test.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="faiss_test_"))
    yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """
    Generate a deterministic set of 3 normalized embedding vectors.

    Returns:
        A numpy array of shape (3, 384) with L2-normalized float32 vectors.
    """
    rng = np.random.RandomState(42)
    vectors = rng.rand(3, 384).astype(np.float32)
    # L2-normalize for cosine similarity via inner product
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / norms
    return vectors


@pytest.fixture
def sample_metadata() -> list[dict[str, Any]]:
    """
    Generate metadata entries corresponding to the 3 sample embeddings.

    Returns:
        A list of 3 metadata dicts with doc_id, filename, page, chunk_index, and text.
    """
    return [
        {
            "doc_id": "doc-001",
            "filename": "report.pdf",
            "page": 1,
            "chunk_index": 0,
            "text": "Company revenue grew by 25% in Q3 2024.",
        },
        {
            "doc_id": "doc-001",
            "filename": "report.pdf",
            "page": 2,
            "chunk_index": 1,
            "text": "Operating expenses decreased by 10% year over year.",
        },
        {
            "doc_id": "doc-002",
            "filename": "policy.txt",
            "page": None,
            "chunk_index": 0,
            "text": "All employees must complete security training annually.",
        },
    ]


def _create_store(index_dir: Path) -> FAISSStore:
    """
    Create a FAISSStore with a patched settings pointing to a temp directory.

    Args:
        index_dir: The temporary directory path for index persistence.

    Returns:
        A fresh FAISSStore instance using the temp directory.
    """
    mock_settings = type("MockSettings", (), {
        "faiss_index_abs_path": index_dir,
    })()

    with patch("src.vectorstore.faiss_store.get_settings", return_value=mock_settings):
        # Reset singleton to force re-init with new settings
        FAISSStore._instance = None
        store = FAISSStore()

    return store


def test_add_and_search(
    temp_index_dir: Path,
    sample_embeddings: np.ndarray,
    sample_metadata: list[dict[str, Any]],
) -> None:
    """
    Test adding 3 chunks and searching returns the most relevant result.

    Verifies that search results contain valid scores and metadata,
    and that the top result has the highest similarity score.
    """
    store = _create_store(temp_index_dir)

    # Add documents
    count = store.add_documents(sample_embeddings, sample_metadata)
    assert count == 3
    assert store.total_vectors == 3

    # Search using the first vector as a query (should match itself)
    query_vec = sample_embeddings[0:1]
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]  # sorted by relevance

    # Top result should match the first document's metadata
    top_meta = results[0]["metadata"]
    assert top_meta["doc_id"] == "doc-001"
    assert top_meta["filename"] == "report.pdf"
    assert "text" in top_meta


def test_delete_by_doc_id(
    temp_index_dir: Path,
    sample_embeddings: np.ndarray,
    sample_metadata: list[dict[str, Any]],
) -> None:
    """
    Test adding documents then deleting by doc_id removes them from the index.

    Verifies that after deletion, the doc_id no longer appears in the
    document listing and the vector count is reduced.
    """
    store = _create_store(temp_index_dir)

    # Add all 3 chunks (2 for doc-001, 1 for doc-002)
    store.add_documents(sample_embeddings, sample_metadata)
    assert store.total_vectors == 3

    # Delete doc-001 (should remove 2 vectors)
    removed = store.delete_by_doc_id("doc-001")
    assert removed == 2
    assert store.total_vectors == 1

    # Verify doc-001 is gone from listing
    docs = store.list_documents()
    doc_ids = [d["doc_id"] for d in docs]
    assert "doc-001" not in doc_ids
    assert "doc-002" in doc_ids


def test_persistence(
    temp_index_dir: Path,
    sample_embeddings: np.ndarray,
    sample_metadata: list[dict[str, Any]],
) -> None:
    """
    Test that saving and reloading the index preserves vectors and metadata.

    Creates a store, adds documents, saves to disk, then creates a new
    store instance that loads from disk. Verifies search still works
    and returns the same results.
    """
    # Create store and add documents (auto-saves)
    store = _create_store(temp_index_dir)
    store.add_documents(sample_embeddings, sample_metadata)

    # Verify files were persisted
    assert (temp_index_dir / FAISS_INDEX_FILE).exists()
    assert (temp_index_dir / METADATA_FILE).exists()

    # Create a NEW store instance that should load from disk
    FAISSStore._instance = None
    store2 = _create_store(temp_index_dir)

    # Verify data was restored
    assert store2.total_vectors == 3
    assert store2.is_initialized

    # Verify search still works
    query_vec = sample_embeddings[2:3]
    results = store2.search(query_vec, top_k=1)
    assert len(results) == 1
    assert results[0]["metadata"]["doc_id"] == "doc-002"


def test_list_documents(
    temp_index_dir: Path,
    sample_embeddings: np.ndarray,
    sample_metadata: list[dict[str, Any]],
) -> None:
    """
    Test listing documents returns both docs with correct metadata.

    Adds 3 chunks across 2 documents and verifies the listing shows
    both documents with their respective chunk counts.
    """
    store = _create_store(temp_index_dir)
    store.add_documents(sample_embeddings, sample_metadata)

    docs = store.list_documents()
    assert len(docs) == 2

    # Build a lookup by doc_id
    doc_map = {d["doc_id"]: d for d in docs}

    # doc-001 has 2 chunks
    assert doc_map["doc-001"]["filename"] == "report.pdf"
    assert doc_map["doc-001"]["chunk_count"] == 2
    assert "uploaded_at" in doc_map["doc-001"]

    # doc-002 has 1 chunk
    assert doc_map["doc-002"]["filename"] == "policy.txt"
    assert doc_map["doc-002"]["chunk_count"] == 1


def test_empty_search(temp_index_dir: Path) -> None:
    """
    Test that searching an empty/uninitialized index raises RuntimeError.

    Verifies that the store properly signals when no documents have been
    indexed yet, rather than returning empty results silently.
    """
    store = _create_store(temp_index_dir)

    query_vec = np.random.rand(1, 384).astype(np.float32)

    with pytest.raises(RuntimeError, match="empty or not initialized"):
        store.search(query_vec, top_k=3)
