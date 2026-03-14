"""
Document retriever module for Enterprise Document Intelligence.

Provides similarity search over the FAISS vector store by embedding
user queries with the same SentenceTransformer model used during
ingestion. Returns ranked results with metadata and cosine similarity scores.
"""

from typing import Any

from src.embeddings.embedding_model import EmbeddingModel, get_embedding_model
from src.vectorstore.faiss_store import FAISSStore, get_faiss_store
from src.utils.logger import logger


class DocumentRetriever:
    """
    Retrieves relevant document chunks from the FAISS store for a given query.

    Embeds the query using the same SentenceTransformer model used during
    document ingestion, then performs cosine similarity search via FAISS
    IndexFlatIP on L2-normalized vectors.
    """

    def __init__(
        self,
        faiss_store: FAISSStore,
        embedding_model: EmbeddingModel,
    ) -> None:
        """
        Initialize the retriever with a FAISS store and embedding model.

        Args:
            faiss_store: The FAISSStore singleton instance for vector search.
            embedding_model: The EmbeddingModel singleton instance for query encoding.
        """
        self._store = faiss_store
        self._model = embedding_model

        logger.info(
            "DocumentRetriever initialized | model={} index_vectors={}",
            self._model.model_name,
            self._store.total_vectors,
        )

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """
        Retrieve the top-k most relevant document chunks for a query.

        Embeds the query, searches the FAISS index, and returns results
        with text, score, and metadata.

        Args:
            query: The user's natural language question.
            top_k: Number of nearest neighbors to return (default 4).

        Returns:
            A list of result dicts, each containing:
                - text (str): The chunk text content.
                - score (float): Cosine similarity score (0.0 to 1.0).
                - metadata (dict): Source metadata with filename, page,
                  doc_id, and chunk_index.

        Raises:
            ValueError: If the query is empty or whitespace-only.
            RuntimeError: If the FAISS index is not initialized.
        """
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")

        logger.info("Retrieving documents | query='{}' top_k={}", query[:80], top_k)

        # Encode the query — returns shape (1, dimension), already L2-normalized
        query_vector = self._model.encode_query(query)

        # Search the FAISS index
        raw_results = self._store.search(query_vector, top_k)

        # Format results with text extracted from metadata
        results: list[dict[str, Any]] = []
        for item in raw_results:
            metadata = item["metadata"]
            results.append(
                {
                    "text": metadata.get("text", ""),
                    "score": item["score"],
                    "metadata": {
                        "filename": metadata.get("filename", "unknown"),
                        "page": metadata.get("page"),
                        "doc_id": metadata.get("doc_id", "unknown"),
                        "chunk_index": metadata.get("chunk_index", 0),
                    },
                }
            )

        logger.info(
            "Retrieval complete | query='{}' results_returned={}",
            query[:80],
            len(results),
        )

        return results

    def retrieve_with_scores(
        self, query: str, top_k: int = 4
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant chunks with explicit cosine similarity scores.

        Identical to retrieve() — included as a named alias for API
        clarity when callers specifically need score-aware results.

        Args:
            query: The user's natural language question.
            top_k: Number of nearest neighbors to return (default 4).

        Returns:
            A list of result dicts identical to retrieve(), each containing
            text, score, and metadata.
        """
        return self.retrieve(query, top_k)


def get_retriever() -> DocumentRetriever:
    """
    Create and return a DocumentRetriever wired to the singleton stores.

    Factory function providing a clean interface for obtaining a
    retriever instance backed by the application-wide FAISS store
    and embedding model.

    Returns:
        A DocumentRetriever instance.
    """
    return DocumentRetriever(
        faiss_store=get_faiss_store(),
        embedding_model=get_embedding_model(),
    )
