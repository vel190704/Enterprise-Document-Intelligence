"""
Text splitter module for Enterprise Document Intelligence.

Uses LangChain's RecursiveCharacterTextSplitter to break document segments
into smaller, overlapping chunks suitable for embedding and vector storage.
Metadata from the original segments is preserved through the splitting process.
"""

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import get_settings
from src.utils.logger import logger


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Create a RecursiveCharacterTextSplitter configured from application settings.

    The splitter uses a hierarchy of separators (paragraph, sentence, word,
    character) to find the best split points, keeping chunks semantically
    coherent.

    Returns:
        A configured RecursiveCharacterTextSplitter instance.
    """
    settings = get_settings()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )

    logger.debug(
        "Text splitter created | chunk_size={} chunk_overlap={}",
        settings.CHUNK_SIZE,
        settings.CHUNK_OVERLAP,
    )

    return splitter


def split_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Split document segments into smaller chunks while preserving metadata.

    Takes the raw segments produced by the document loader and splits each
    one into chunks using the configured RecursiveCharacterTextSplitter.
    Every resulting chunk inherits the metadata from its parent segment
    and receives an additional 'chunk_index' field.

    Args:
        segments: A list of segment dicts, each containing:
            - text (str): The segment text content.
            - metadata (dict): Metadata with 'filename', 'page', 'doc_id'.

    Returns:
        A list of chunk dicts, each containing:
            - text (str): The chunk text content.
            - metadata (dict): Original metadata plus 'chunk_index' (0-indexed).

    Raises:
        ValueError: If segments list is empty.
    """
    if not segments:
        logger.warning("No segments provided for splitting")
        raise ValueError("Cannot split an empty segments list.")

    splitter = get_text_splitter()
    all_chunks: list[dict[str, Any]] = []

    for segment in segments:
        text = segment["text"]
        metadata = segment["metadata"]

        # Skip segments with no meaningful text
        if not text.strip():
            logger.debug(
                "Skipping empty segment | filename={} page={}",
                metadata.get("filename"),
                metadata.get("page"),
            )
            continue

        # Split the segment text into chunks
        chunk_texts = splitter.split_text(text)

        for chunk_index, chunk_text in enumerate(chunk_texts):
            chunk = {
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index,
                },
            }
            all_chunks.append(chunk)

    logger.info(
        "Text splitting complete | input_segments={} output_chunks={}",
        len(segments),
        len(all_chunks),
    )

    return all_chunks
