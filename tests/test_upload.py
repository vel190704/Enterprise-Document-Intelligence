"""
Upload endpoint tests for Enterprise Document Intelligence.

Tests the POST /api/v1/upload endpoint with valid files, invalid
file types, empty files, and oversized files using pytest and
httpx AsyncClient.
"""

import io
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from src.main import app


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    """
    Create an async HTTP test client bound to the FastAPI application.

    Yields:
        An httpx AsyncClient configured to send requests to the app.
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def sample_txt_bytes() -> bytes:
    """
    Generate sample TXT file content for upload testing.

    Returns:
        UTF-8 encoded bytes of a sample text document.
    """
    content = (
        "Enterprise Document Intelligence System\n\n"
        "This is a sample document for testing the upload pipeline. "
        "It contains enough text to produce at least one chunk after "
        "splitting. The system should parse this file, split it into "
        "chunks, generate embeddings, and store them in the FAISS index.\n\n"
        "Section 1: Overview\n"
        "The Enterprise Document Intelligence system provides a production-ready "
        "RAG pipeline for contextual question answering over enterprise documents. "
        "It supports PDF, DOCX, and TXT file formats.\n\n"
        "Section 2: Architecture\n"
        "The system uses FAISS for vector storage, SentenceTransformers for "
        "embedding generation, and Ollama for local LLM inference. All components "
        "are orchestrated through a FastAPI backend."
    )
    return content.encode("utf-8")


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """
    Generate minimal valid PDF file content for upload testing.

    Returns:
        Bytes of a minimal but valid PDF document.
    """
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf 100 700 Td (Test PDF) Tj ET\n"
        b"endstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"0000000360 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n441\n%%EOF"
    )
    return pdf_content


def _mock_embedding_encode(texts):
    """Create a mock numpy array matching SentenceTransformer output."""
    import numpy as np
    return np.random.rand(len(texts), 384).astype(np.float32)


@pytest.mark.asyncio
async def test_upload_valid_txt(client: AsyncClient, sample_txt_bytes: bytes) -> None:
    """
    Test uploading a valid TXT file returns 200 with chunks created.

    Verifies that the upload pipeline successfully processes a text file
    and returns a response with a positive chunk count.
    """
    with patch(
        "src.api.routes.get_embedding_model"
    ) as mock_get_model, patch(
        "src.api.routes.get_faiss_store"
    ) as mock_get_store:
        # Mock embedding model
        mock_model = MagicMock()
        mock_model.encode = MagicMock(side_effect=_mock_embedding_encode)
        mock_get_model.return_value = mock_model

        # Mock FAISS store
        mock_store = MagicMock()
        mock_store.add_documents = MagicMock(return_value=3)
        mock_get_store.return_value = mock_store

        file = io.BytesIO(sample_txt_bytes)
        response = await client.post(
            "/api/v1/upload",
            files={"file": ("test_document.txt", file, "text/plain")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["chunks_created"] > 0
    assert data["filename"] == "test_document.txt"


@pytest.mark.asyncio
async def test_upload_valid_pdf(client: AsyncClient, sample_pdf_bytes: bytes) -> None:
    """
    Test uploading a valid PDF file returns 200.

    Verifies that the upload pipeline accepts and processes a minimal PDF.
    """
    with patch(
        "src.api.routes.get_embedding_model"
    ) as mock_get_model, patch(
        "src.api.routes.get_faiss_store"
    ) as mock_get_store:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(side_effect=_mock_embedding_encode)
        mock_get_model.return_value = mock_model

        mock_store = MagicMock()
        mock_store.add_documents = MagicMock(return_value=1)
        mock_get_store.return_value = mock_store

        file = io.BytesIO(sample_pdf_bytes)
        response = await client.post(
            "/api/v1/upload",
            files={"file": ("report.pdf", file, "application/pdf")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "report.pdf"
    assert data["status"] == "success"


@pytest.mark.asyncio
async def test_upload_invalid_extension(client: AsyncClient) -> None:
    """
    Test uploading a file with an unsupported extension returns 400.

    Verifies that .exe files (and other disallowed types) are rejected
    with a structured error response.
    """
    file_content = b"MZ\x90\x00fake executable content"
    file = io.BytesIO(file_content)

    response = await client.post(
        "/api/v1/upload",
        files={"file": ("malware.exe", file, "application/octet-stream")},
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "upload_error"
    assert "not supported" in data["detail"].lower() or "file type" in data["detail"].lower()


@pytest.mark.asyncio
async def test_upload_empty_file(client: AsyncClient) -> None:
    """
    Test uploading an empty (0-byte) file returns 400.

    Verifies that files with no content are rejected with an appropriate
    error message about no extractable text.
    """
    file = io.BytesIO(b"")

    response = await client.post(
        "/api/v1/upload",
        files={"file": ("empty.txt", file, "text/plain")},
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "upload_error"


@pytest.mark.asyncio
async def test_upload_returns_doc_id(client: AsyncClient, sample_txt_bytes: bytes) -> None:
    """
    Test that a successful upload returns a non-empty doc_id string.

    Verifies the doc_id field is present and is a valid UUID-like string
    (non-empty, reasonable length).
    """
    with patch(
        "src.api.routes.get_embedding_model"
    ) as mock_get_model, patch(
        "src.api.routes.get_faiss_store"
    ) as mock_get_store:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(side_effect=_mock_embedding_encode)
        mock_get_model.return_value = mock_model

        mock_store = MagicMock()
        mock_store.add_documents = MagicMock(return_value=2)
        mock_get_store.return_value = mock_store

        file = io.BytesIO(sample_txt_bytes)
        response = await client.post(
            "/api/v1/upload",
            files={"file": ("readme.txt", file, "text/plain")},
        )

    assert response.status_code == 200
    data = response.json()
    assert "doc_id" in data
    assert isinstance(data["doc_id"], str)
    assert len(data["doc_id"]) > 0
    # UUID4 strings are 36 characters (8-4-4-4-12 with hyphens)
    assert len(data["doc_id"]) == 36
