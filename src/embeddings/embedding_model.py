"""
Embedding model module for Enterprise Document Intelligence.

Provides a singleton wrapper around SentenceTransformers to generate
normalized vector embeddings for text. The model is loaded once at
startup and reused for all subsequent encoding requests.
"""

import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config.settings import get_settings
from src.utils.logger import logger


class EmbeddingModel:
    """
    Thread-safe singleton wrapper for SentenceTransformer embedding model.

    Loads the model specified in settings on first access and reuses it
    for all subsequent calls. All embeddings are L2-normalized so that
    dot product equals cosine similarity (required for FAISS IndexFlatIP).
    """

    _instance: "EmbeddingModel | None" = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "EmbeddingModel":
        """
        Ensure only one instance of EmbeddingModel exists (singleton).

        Returns:
            The singleton EmbeddingModel instance.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """
        Initialize the SentenceTransformer model on first instantiation.

        Subsequent calls to __init__ are no-ops due to the _initialized flag.
        """
        if self._initialized:
            return

        settings = get_settings()
        self._model_name: str = settings.EMBEDDING_MODEL

        logger.info("Loading embedding model | model={}", self._model_name)

        try:
            self._model: SentenceTransformer = SentenceTransformer(self._model_name)
        except Exception as e:
            logger.error(
                "Failed to load embedding model | model={} error={}",
                self._model_name,
                str(e),
            )
            raise RuntimeError(
                f"Could not load embedding model '{self._model_name}': {e}"
            ) from e

        self._dimension: int = self._model.get_sentence_embedding_dimension()
        self._initialized = True

        logger.info(
            "Embedding model loaded | model={} dimension={}",
            self._model_name,
            self._dimension,
        )

    @property
    def dimension(self) -> int:
        """
        Return the dimensionality of the embedding vectors.

        Returns:
            The integer dimension of the model's output vectors.
        """
        return self._dimension

    @property
    def model_name(self) -> str:
        """
        Return the name of the loaded embedding model.

        Returns:
            The model name string from settings.
        """
        return self._model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of text strings into normalized embedding vectors.

        Embeddings are L2-normalized so that inner product (dot product)
        is equivalent to cosine similarity. This is required for correct
        similarity ranking with FAISS IndexFlatIP.

        Args:
            texts: A list of text strings to encode.

        Returns:
            A numpy array of shape (len(texts), dimension) with float32
            normalized embedding vectors.

        Raises:
            ValueError: If the texts list is empty.
            RuntimeError: If encoding fails.
        """
        if not texts:
            logger.warning("Empty text list provided for encoding")
            raise ValueError("Cannot encode an empty list of texts.")

        logger.debug("Encoding texts | count={}", len(texts))

        try:
            embeddings = self._model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as e:
            logger.error("Encoding failed | error={}", str(e))
            raise RuntimeError(f"Failed to encode texts: {e}") from e

        # Ensure float32 dtype for FAISS compatibility
        embeddings = embeddings.astype(np.float32)

        logger.debug(
            "Encoding complete | count={} shape={}",
            len(texts),
            embeddings.shape,
        )

        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string into a normalized embedding vector.

        Convenience method that wraps encode() for single-query use cases.
        Returns a 2D array of shape (1, dimension) for direct use with FAISS.

        Args:
            query: The query text string to encode.

        Returns:
            A numpy array of shape (1, dimension) with the normalized
            query embedding.

        Raises:
            ValueError: If the query string is empty or whitespace-only.
        """
        if not query.strip():
            logger.warning("Empty query provided for encoding")
            raise ValueError("Cannot encode an empty query string.")

        return self.encode([query])


def get_embedding_model() -> EmbeddingModel:
    """
    Get the singleton EmbeddingModel instance.

    Factory function that provides a clean interface for obtaining
    the embedding model throughout the application.

    Returns:
        The singleton EmbeddingModel instance, initialized on first call.
    """
    return EmbeddingModel()
