"""
File handler module for Enterprise Document Intelligence.

Provides utilities for saving uploaded files to disk and deleting them
when documents are removed from the system. All file operations are
validated for allowed extensions and size limits before execution.
"""

import uuid
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from src.config.settings import get_settings
from src.utils.logger import logger

# Allowed file extensions for upload
ALLOWED_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt"}


def validate_file_extension(filename: str) -> str:
    """
    Validate that the uploaded file has an allowed extension.

    Args:
        filename: The original filename from the upload.

    Returns:
        The lowercased file extension (e.g., ".pdf").

    Raises:
        ValueError: If the file extension is not in ALLOWED_EXTENSIONS.
    """
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        logger.warning(
            "Rejected file with invalid extension | filename={} extension={}",
            filename,
            extension,
        )
        raise ValueError(
            f"File type '{extension}' is not supported. "
            f"Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    return extension


def validate_file_size(content: bytes) -> None:
    """
    Validate that the uploaded file does not exceed the maximum size limit.

    Args:
        content: The raw file content as bytes.

    Raises:
        ValueError: If the file size exceeds MAX_UPLOAD_SIZE_MB.
    """
    settings = get_settings()
    file_size = len(content)
    if file_size > settings.max_upload_size_bytes:
        size_mb = file_size / (1024 * 1024)
        logger.warning(
            "Rejected oversized file | size_mb={:.2f} max_mb={}",
            size_mb,
            settings.MAX_UPLOAD_SIZE_MB,
        )
        raise ValueError(
            f"File size ({size_mb:.2f} MB) exceeds the maximum "
            f"allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )


def generate_doc_id() -> str:
    """
    Generate a unique document identifier.

    Returns:
        A UUID4 string to uniquely identify a document.
    """
    return str(uuid.uuid4())


async def save_uploaded_file(file: UploadFile) -> dict[str, str]:
    """
    Validate and save an uploaded file to the documents directory.

    The file is saved with its original name nested inside a directory
    named after the generated doc_id, ensuring uniqueness even when
    multiple files share the same filename.

    Directory structure:
        data/documents/<doc_id>/<original_filename>

    Args:
        file: The FastAPI UploadFile object from the request.

    Returns:
        A dict containing:
            - doc_id: The generated unique document ID.
            - filename: The original filename.
            - file_path: The absolute path where the file was saved.
            - extension: The validated file extension.

    Raises:
        ValueError: If the file type is not allowed or exceeds size limits.
    """
    settings = get_settings()
    filename = file.filename or "unnamed_file"

    # Validate extension
    extension = validate_file_extension(filename)

    # Read and validate size
    content = await file.read()
    validate_file_size(content)

    # Generate unique doc ID and create directory
    doc_id = generate_doc_id()
    doc_dir = settings.docs_abs_path / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    # Write file to disk
    file_path = doc_dir / filename
    file_path.write_bytes(content)

    logger.info(
        "File saved | doc_id={} filename={} size_bytes={} path={}",
        doc_id,
        filename,
        len(content),
        file_path,
    )

    return {
        "doc_id": doc_id,
        "filename": filename,
        "file_path": str(file_path),
        "extension": extension,
    }


def delete_document_file(doc_id: str) -> bool:
    """
    Delete the document directory and all its contents for a given doc_id.

    Args:
        doc_id: The unique document identifier.

    Returns:
        True if the directory was found and deleted, False if it did not exist.
    """
    settings = get_settings()
    doc_dir = settings.docs_abs_path / doc_id

    if not doc_dir.exists():
        logger.warning("Document directory not found for deletion | doc_id={}", doc_id)
        return False

    # Remove all files inside the document directory, then the directory itself
    for child in doc_dir.iterdir():
        child.unlink()
        logger.debug("Deleted file | path={}", child)

    doc_dir.rmdir()
    logger.info("Document directory deleted | doc_id={}", doc_id)
    return True


def get_file_path(doc_id: str) -> Optional[Path]:
    """
    Retrieve the path of the stored file for a given doc_id.

    Looks inside the document directory (data/documents/<doc_id>/) and
    returns the first file found.

    Args:
        doc_id: The unique document identifier.

    Returns:
        The Path to the stored file, or None if no file is found.
    """
    settings = get_settings()
    doc_dir = settings.docs_abs_path / doc_id

    if not doc_dir.exists():
        logger.warning("Document directory not found | doc_id={}", doc_id)
        return None

    for child in doc_dir.iterdir():
        if child.is_file() and child.name != ".gitkeep":
            return child

    logger.warning("Document directory is empty | doc_id={}", doc_id)
    return None
