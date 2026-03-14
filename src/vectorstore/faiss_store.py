"""
FAISS vector store module for Enterprise Document Intelligence.

Manages FAISS IndexFlatIP (inner product) for cosine similarity search
over normalized embeddings. Metadata is stored in a parallel Python list
since FAISS only handles raw vectors. The index and metadata are persisted
to disk as binary files and automatically saved after every write operation.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np

from src.config.settings import get_settings
from src.utils.logger import logger

# Filenames for persisted FAISS data
FAISS_INDEX_FILE: str = "index.faiss"
METADATA_FILE: str = "metadata.json"


class FAISSStore:
    """
    Thread-safe FAISS vector store with metadata management and disk persistence.

    Uses IndexFlatIP (inner product) which, when combined with L2-normalized
    embeddings, computes cosine similarity. Metadata is stored in a parallel
    list and serialized to JSON alongside the FAISS binary index.
    """

    _instance: "FAISSStore | None" = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "FAISSStore":
        """
        Ensure only one instance of FAISSStore exists (singleton).

        Returns:
            The singleton FAISSStore instance.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """
        Initialize the FAISS index and metadata store.

        On first instantiation, attempts to load a persisted index from disk.
        If no persisted index exists, creates a new empty index. Subsequent
        calls are no-ops due to the _initialized flag.
        """
        if self._initialized:
            return

        settings = get_settings()
        self._index_dir: Path = settings.faiss_index_abs_path
        self._index_dir.mkdir(parents=True, exist_ok=True)

        self._index: Optional[faiss.IndexFlatIP] = None
        self._metadata: list[dict[str, Any]] = []
        self._dimension: Optional[int] = None
        self._write_lock: threading.Lock = threading.Lock()

        # Attempt to load existing index from disk
        loaded = self._load_from_disk()
        if not loaded:
            logger.info("No existing FAISS index found — will create on first add")

        self._initialized = True

    def _load_from_disk(self) -> bool:
        """
        Load the FAISS index and metadata from disk.

        Returns:
            True if both index and metadata were loaded successfully,
            False if files do not exist or are corrupted.
        """
        index_path = self._index_dir / FAISS_INDEX_FILE
        metadata_path = self._index_dir / METADATA_FILE

        if not index_path.exists() or not metadata_path.exists():
            logger.debug("Persisted index files not found | dir={}", self._index_dir)
            return False

        try:
            self._index = faiss.read_index(str(index_path))
            self._dimension = self._index.d

            with open(metadata_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

            logger.info(
                "FAISS index loaded from disk | vectors={} dimension={} metadata_entries={}",
                self._index.ntotal,
                self._dimension,
                len(self._metadata),
            )
            return True

        except Exception as e:
            logger.error("Failed to load FAISS index from disk | error={}", str(e))
            self._index = None
            self._metadata = []
            self._dimension = None
            return False

    def _save_to_disk(self) -> None:
        """
        Persist the FAISS index and metadata to disk.

        Writes the FAISS binary index and the metadata JSON file
        atomically (metadata is written to a temp file then renamed).

        Raises:
            RuntimeError: If the index has not been initialized.
        """
        if self._index is None:
            logger.warning("Cannot save — FAISS index not initialized")
            return

        index_path = self._index_dir / FAISS_INDEX_FILE
        metadata_path = self._index_dir / METADATA_FILE

        try:
            faiss.write_index(self._index, str(index_path))

            # Write metadata to a temp file first, then rename for atomicity
            tmp_metadata_path = metadata_path.with_suffix(".tmp")
            with open(tmp_metadata_path, "w", encoding="utf-8") as f:
                json.dump(self._metadata, f, ensure_ascii=False, default=str)
            tmp_metadata_path.replace(metadata_path)

            logger.debug(
                "FAISS index saved to disk | vectors={} metadata_entries={}",
                self._index.ntotal,
                len(self._metadata),
            )

        except Exception as e:
            logger.error("Failed to save FAISS index to disk | error={}", str(e))
            raise RuntimeError(f"Failed to persist FAISS index: {e}") from e

    def _ensure_index(self, dimension: int) -> None:
        """
        Ensure the FAISS index is initialized with the given dimension.

        Creates a new IndexFlatIP if no index exists. Validates dimension
        consistency if an index already exists.

        Args:
            dimension: The embedding vector dimension.

        Raises:
            ValueError: If the provided dimension does not match the existing index.
        """
        if self._index is None:
            self._index = faiss.IndexFlatIP(dimension)
            self._dimension = dimension
            logger.info("Created new FAISS IndexFlatIP | dimension={}", dimension)
        elif self._dimension != dimension:
            raise ValueError(
                f"Dimension mismatch: index has {self._dimension}, "
                f"but received vectors with {dimension}"
            )

    def add_documents(
        self,
        embeddings: np.ndarray,
        metadata_list: list[dict[str, Any]],
    ) -> int:
        """
        Add document embeddings and their metadata to the FAISS index.

        Thread-safe: acquires a write lock before modifying the index.
        Auto-saves to disk after a successful add.

        Args:
            embeddings: Numpy array of shape (n, dimension) with float32 vectors.
            metadata_list: List of metadata dicts, one per embedding vector.
                Each dict should contain 'filename', 'page', 'doc_id',
                'chunk_index', and 'text'.

        Returns:
            The number of vectors successfully added.

        Raises:
            ValueError: If embeddings and metadata_list have mismatched lengths.
        """
        if len(embeddings) != len(metadata_list):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) does not match "
                f"metadata count ({len(metadata_list)})"
            )

        with self._write_lock:
            dimension = embeddings.shape[1]
            self._ensure_index(dimension)

            # Add 'uploaded_at' timestamp to each metadata entry
            upload_time = datetime.now(timezone.utc).isoformat()
            for meta in metadata_list:
                meta["uploaded_at"] = upload_time

            self._index.add(embeddings)
            self._metadata.extend(metadata_list)

            self._save_to_disk()

        count = len(embeddings)
        logger.info(
            "Documents added to FAISS | new_vectors={} total_vectors={}",
            count,
            self._index.ntotal,
        )

        return count

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """
        Search the FAISS index for the top-k most similar vectors.

        Args:
            query_vector: Numpy array of shape (1, dimension) with the query embedding.
            top_k: Number of nearest neighbors to return.

        Returns:
            A list of result dicts, each containing:
                - score (float): Cosine similarity score.
                - metadata (dict): The associated metadata for the matched vector.

        Raises:
            RuntimeError: If the FAISS index has not been initialized.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Search attempted on empty or uninitialized index")
            raise RuntimeError(
                "FAISS index is empty or not initialized. "
                "Upload documents before querying."
            )

        # Clamp top_k to the number of available vectors
        effective_k = min(top_k, self._index.ntotal)

        scores, indices = self._index.search(query_vector, effective_k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {
                    "score": float(score),
                    "metadata": self._metadata[idx],
                }
            )

        logger.debug(
            "FAISS search complete | top_k={} results_returned={}",
            top_k,
            len(results),
        )

        return results

    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all vectors associated with a given document ID.

        Since FAISS IndexFlatIP does not support selective deletion, this
        method rebuilds the index from scratch excluding vectors that
        belong to the specified doc_id. Thread-safe via write lock.

        Args:
            doc_id: The unique document identifier whose vectors should be removed.

        Returns:
            The number of vectors that were removed.

        Raises:
            RuntimeError: If the FAISS index has not been initialized.
        """
        if self._index is None:
            logger.warning("Delete attempted on uninitialized index | doc_id={}", doc_id)
            raise RuntimeError("FAISS index is not initialized.")

        with self._write_lock:
            # Identify indices to keep (those NOT matching doc_id)
            keep_indices: list[int] = []
            keep_metadata: list[dict[str, Any]] = []

            for i, meta in enumerate(self._metadata):
                if meta.get("doc_id") != doc_id:
                    keep_indices.append(i)
                    keep_metadata.append(meta)

            removed_count = len(self._metadata) - len(keep_indices)

            if removed_count == 0:
                logger.warning("No vectors found for doc_id={}", doc_id)
                return 0

            # Rebuild the index with remaining vectors
            if keep_indices:
                remaining_vectors = np.array(
                    [self._index.reconstruct(i) for i in keep_indices],
                    dtype=np.float32,
                )
                new_index = faiss.IndexFlatIP(self._dimension)
                new_index.add(remaining_vectors)
                self._index = new_index
            else:
                self._index = faiss.IndexFlatIP(self._dimension)

            self._metadata = keep_metadata
            self._save_to_disk()

        logger.info(
            "Vectors deleted from FAISS | doc_id={} removed={} remaining={}",
            doc_id,
            removed_count,
            self._index.ntotal,
        )

        return removed_count

    def list_documents(self) -> list[dict[str, Any]]:
        """
        List all unique documents stored in the index with their chunk counts.

        Aggregates metadata entries by doc_id to produce a summary of
        each document including filename, chunk count, and upload timestamp.

        Returns:
            A list of document summary dicts, each containing:
                - doc_id (str): The unique document identifier.
                - filename (str): The original filename.
                - chunk_count (int): Number of chunks for this document.
                - uploaded_at (str): ISO timestamp of when the document was uploaded.
        """
        if not self._metadata:
            return []

        doc_map: dict[str, dict[str, Any]] = {}
        for meta in self._metadata:
            doc_id = meta.get("doc_id", "unknown")
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("filename", "unknown"),
                    "chunk_count": 0,
                    "uploaded_at": meta.get("uploaded_at", "unknown"),
                }
            doc_map[doc_id]["chunk_count"] += 1

        documents = list(doc_map.values())

        logger.debug("Listed documents | unique_documents={}", len(documents))

        return documents

    @property
    def total_vectors(self) -> int:
        """
        Return the total number of vectors in the index.

        Returns:
            The count of vectors, or 0 if the index is not initialized.
        """
        if self._index is None:
            return 0
        return self._index.ntotal

    @property
    def is_initialized(self) -> bool:
        """
        Check whether the FAISS index has been initialized.

        Returns:
            True if the index exists (even if empty), False otherwise.
        """
        return self._index is not None


def get_faiss_store() -> FAISSStore:
    """
    Get the singleton FAISSStore instance.

    Factory function providing a clean interface for obtaining the
    FAISS store throughout the application.

    Returns:
        The singleton FAISSStore instance.
    """
    return FAISSStore()
