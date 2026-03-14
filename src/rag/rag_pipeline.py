"""
RAG pipeline module for Enterprise Document Intelligence.

Orchestrates the full Retrieval-Augmented Generation flow: embeds the
user query, retrieves relevant chunks from FAISS, constructs a grounded
prompt with the retrieved context, and sends it to the Ollama LLM for
answer generation. Supports both blocking and streaming response modes.
"""

import time
from typing import Any, AsyncGenerator

from src.rag.retriever import DocumentRetriever, get_retriever
from src.llm.ollama_client import OllamaClient, get_ollama_client
from src.utils.logger import logger


RAG_PROMPT_TEMPLATE: str = """You are an expert enterprise document assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, respond exactly with:
'I don't have enough information in the uploaded documents to answer this.'
Do not make up information. Be concise and precise.

Context:
{context}

Question: {question}

Answer:"""


class RAGPipeline:
    """
    Orchestrates the full RAG flow from query to grounded answer.

    Coordinates the document retriever (embedding + FAISS search) with
    the Ollama LLM client to produce answers that are strictly grounded
    in the uploaded document corpus.
    """

    def __init__(
        self,
        retriever: DocumentRetriever,
        ollama_client: OllamaClient,
    ) -> None:
        """
        Initialize the RAG pipeline with a retriever and LLM client.

        Args:
            retriever: The DocumentRetriever for similarity search.
            ollama_client: The OllamaClient for LLM text generation.
        """
        self._retriever = retriever
        self._ollama = ollama_client

        logger.info(
            "RAGPipeline initialized | model={}",
            self._ollama.model,
        )

    def _build_context(self, results: list[dict[str, Any]]) -> str:
        """
        Build a formatted context string from retrieved document chunks.

        Each chunk is prefixed with its source metadata (filename, page)
        so the LLM can attribute information and the user can trace answers
        back to their source documents.

        Args:
            results: List of retrieval result dicts from DocumentRetriever.

        Returns:
            A formatted string containing all chunk texts with source headers.
        """
        context_parts: list[str] = []

        for i, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})
            filename = metadata.get("filename", "unknown")
            page = metadata.get("page")
            score = result.get("score", 0.0)

            # Build source header
            source_label = f"[Source {i}: {filename}"
            if page is not None:
                source_label += f", Page {page}"
            source_label += f" | Relevance: {score:.3f}]"

            context_parts.append(f"{source_label}\n{result.get('text', '')}")

        return "\n\n---\n\n".join(context_parts)

    def _build_prompt(self, context: str, question: str) -> str:
        """
        Build the final LLM prompt by inserting context and question into template.

        Args:
            context: The formatted context string from retrieved chunks.
            question: The user's original question.

        Returns:
            The fully rendered prompt string ready for the LLM.
        """
        return RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    def _format_sources(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Format retrieval results into a clean source list for the API response.

        Args:
            results: Raw retrieval results from DocumentRetriever.

        Returns:
            A list of source dicts with text, filename, page, doc_id, and score.
        """
        sources: list[dict[str, Any]] = []

        for result in results:
            metadata = result.get("metadata", {})
            sources.append(
                {
                    "text": result.get("text", ""),
                    "filename": metadata.get("filename", "unknown"),
                    "page": metadata.get("page"),
                    "doc_id": metadata.get("doc_id", "unknown"),
                    "score": round(result.get("score", 0.0), 4),
                }
            )

        return sources

    async def run(
        self, question: str, top_k: int = 4
    ) -> dict[str, Any]:
        """
        Execute the full RAG pipeline and return a complete answer.

        Flow: embed query -> FAISS search -> build prompt -> LLM generate.

        Args:
            question: The user's natural language question.
            top_k: Number of context chunks to retrieve (default 4).

        Returns:
            A dict containing:
                - answer (str): The LLM-generated answer.
                - sources (list[dict]): Source chunks used for context.
                - context_used (str): The raw context string sent to the LLM.
                - processing_time_ms (float): Total pipeline execution time.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If retrieval or LLM generation fails.
        """
        start_time = time.perf_counter()

        logger.info("RAG pipeline started | question='{}' top_k={}", question[:80], top_k)

        # Step 1: Retrieve relevant chunks
        try:
            results = self._retriever.retrieve(question, top_k)
        except RuntimeError:
            # Index is empty or not initialized
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.warning("No documents in index | question='{}'", question[:80])
            return {
                "answer": "No relevant documents found. Please upload documents first.",
                "sources": [],
                "context_used": "",
                "processing_time_ms": round(elapsed_ms, 2),
            }

        if not results:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.warning("No results returned | question='{}'", question[:80])
            return {
                "answer": "No relevant documents found. Please upload documents first.",
                "sources": [],
                "context_used": "",
                "processing_time_ms": round(elapsed_ms, 2),
            }

        # Step 2: Build context and prompt
        context = self._build_context(results)
        prompt = self._build_prompt(context, question)

        # Step 3: Generate answer via LLM
        answer = await self._ollama.generate(prompt)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "RAG pipeline complete | question='{}' sources={} time_ms={:.2f}",
            question[:80],
            len(results),
            elapsed_ms,
        )

        return {
            "answer": answer.strip(),
            "sources": self._format_sources(results),
            "context_used": context,
            "processing_time_ms": round(elapsed_ms, 2),
        }

    async def run_stream(
        self, question: str, top_k: int = 4
    ) -> AsyncGenerator[str, None]:
        """
        Execute the RAG pipeline and stream answer tokens as they arrive.

        Performs retrieval and prompt building synchronously, then yields
        individual tokens from the Ollama streaming endpoint.

        Args:
            question: The user's natural language question.
            top_k: Number of context chunks to retrieve (default 4).

        Yields:
            Individual text tokens as they are generated by the LLM.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If retrieval or LLM streaming fails.
        """
        logger.info(
            "RAG pipeline streaming started | question='{}' top_k={}",
            question[:80],
            top_k,
        )

        # Step 1: Retrieve relevant chunks
        try:
            results = self._retriever.retrieve(question, top_k)
        except RuntimeError:
            yield "No relevant documents found. Please upload documents first."
            return

        if not results:
            yield "No relevant documents found. Please upload documents first."
            return

        # Step 2: Build context and prompt
        context = self._build_context(results)
        prompt = self._build_prompt(context, question)

        # Step 3: Stream answer tokens from LLM
        async for token in self._ollama.generate_stream(prompt):
            yield token

        logger.info(
            "RAG pipeline streaming complete | question='{}'",
            question[:80],
        )


def get_rag_pipeline() -> RAGPipeline:
    """
    Create and return a RAGPipeline wired to the singleton retriever and LLM client.

    Factory function providing a clean interface for obtaining a pipeline
    instance backed by the application-wide retriever and Ollama client.

    Returns:
        A RAGPipeline instance ready for query processing.
    """
    return RAGPipeline(
        retriever=get_retriever(),
        ollama_client=get_ollama_client(),
    )
