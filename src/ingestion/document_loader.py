"""
Document loader module for Enterprise Document Intelligence.

Parses uploaded PDF, DOCX, and TXT files into structured text segments
with associated metadata. Each segment contains the raw text and metadata
including the source filename, page number (when available), and document ID.
"""

from pathlib import Path
from typing import Any

import PyPDF2
import docx2txt

from src.utils.logger import logger


def load_document(file_path: str, doc_id: str) -> list[dict[str, Any]]:
    """
    Load a document and extract text segments with metadata.

    Detects the file type by extension and delegates to the appropriate
    parser. Returns a list of segments, where each segment is a dict
    containing 'text' and 'metadata' keys.

    Args:
        file_path: Absolute path to the document file on disk.
        doc_id: The unique document identifier for metadata tagging.

    Returns:
        A list of dicts, each with:
            - text (str): The extracted text content.
            - metadata (dict): Contains 'filename', 'page', and 'doc_id'.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist at the given path.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error("File not found | path={}", file_path)
        raise FileNotFoundError(f"Document file not found: {file_path}")

    extension = path.suffix.lower()
    filename = path.name

    logger.info(
        "Loading document | filename={} doc_id={} extension={}",
        filename,
        doc_id,
        extension,
    )

    if extension == ".pdf":
        segments = _load_pdf(path, filename, doc_id)
    elif extension == ".docx":
        segments = _load_docx(path, filename, doc_id)
    elif extension == ".txt":
        segments = _load_txt(path, filename, doc_id)
    else:
        logger.error("Unsupported file type | extension={}", extension)
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            f"Supported types: .pdf, .docx, .txt"
        )

    # Filter out segments with empty or whitespace-only text
    segments = [seg for seg in segments if seg["text"].strip()]

    logger.info(
        "Document loaded | filename={} doc_id={} segments_extracted={}",
        filename,
        doc_id,
        len(segments),
    )

    return segments


def _load_pdf(path: Path, filename: str, doc_id: str) -> list[dict[str, Any]]:
    """
    Extract text from a PDF file page by page using PyPDF2.

    Each page becomes its own segment with the page number stored in
    metadata (1-indexed).

    Args:
        path: Path object pointing to the PDF file.
        filename: Original filename for metadata.
        doc_id: Unique document identifier for metadata.

    Returns:
        A list of segment dicts with text and metadata per page.

    Raises:
        RuntimeError: If the PDF cannot be read or is corrupted.
    """
    segments: list[dict[str, Any]] = []

    try:
        with open(path, "rb") as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            total_pages = len(reader.pages)

            logger.debug(
                "PDF opened | filename={} total_pages={}", filename, total_pages
            )

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                segments.append(
                    {
                        "text": text,
                        "metadata": {
                            "filename": filename,
                            "page": page_num,
                            "doc_id": doc_id,
                        },
                    }
                )
    except PyPDF2.errors.PdfReadError as e:
        logger.error("Failed to read PDF | filename={} error={}", filename, str(e))
        raise RuntimeError(f"Cannot read PDF file '{filename}': {e}") from e

    return segments


def _load_docx(path: Path, filename: str, doc_id: str) -> list[dict[str, Any]]:
    """
    Extract text from a DOCX file using docx2txt.

    DOCX files do not expose reliable page boundaries, so the entire
    document content is returned as a single segment with page set to None.

    Args:
        path: Path object pointing to the DOCX file.
        filename: Original filename for metadata.
        doc_id: Unique document identifier for metadata.

    Returns:
        A list containing a single segment dict with the full document text.

    Raises:
        RuntimeError: If the DOCX file cannot be parsed.
    """
    try:
        text = docx2txt.process(str(path))
        if text is None:
            text = ""
    except Exception as e:
        logger.error("Failed to read DOCX | filename={} error={}", filename, str(e))
        raise RuntimeError(f"Cannot read DOCX file '{filename}': {e}") from e

    segments = [
        {
            "text": text,
            "metadata": {
                "filename": filename,
                "page": None,
                "doc_id": doc_id,
            },
        }
    ]

    return segments


def _load_txt(path: Path, filename: str, doc_id: str) -> list[dict[str, Any]]:
    """
    Read a plain text file with UTF-8 encoding.

    The entire file content is returned as a single segment with
    page set to None.

    Args:
        path: Path object pointing to the TXT file.
        filename: Original filename for metadata.
        doc_id: Unique document identifier for metadata.

    Returns:
        A list containing a single segment dict with the full file text.

    Raises:
        RuntimeError: If the file cannot be read or decoded.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        logger.error(
            "Failed to decode TXT file | filename={} error={}", filename, str(e)
        )
        raise RuntimeError(
            f"Cannot decode text file '{filename}'. Ensure it is UTF-8 encoded: {e}"
        ) from e
    except OSError as e:
        logger.error("Failed to read TXT file | filename={} error={}", filename, str(e))
        raise RuntimeError(f"Cannot read text file '{filename}': {e}") from e

    segments = [
        {
            "text": text,
            "metadata": {
                "filename": filename,
                "page": None,
                "doc_id": doc_id,
            },
        }
    ]

    return segments
