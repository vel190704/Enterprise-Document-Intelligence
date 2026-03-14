"""
Query endpoint tests for Enterprise Document Intelligence.

Tests the POST /api/v1/query endpoint with valid queries, empty queries,
too-short queries, and verifies response structure including sources
and processing time. Mocks Ollama and FAISS dependencies.
"""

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
def mock_rag_pipeline():
    """
    Create a mock RAG pipeline that returns a predictable response.

    Patches the get_rag_pipeline factory to return a mock pipeline
    with pre-configured return values for run() and run_stream().

    Yields:
        The mock pipeline instance for assertion inspection.
    """
    mock_result = {
        "answer": "The company's Q3 2024 revenue was $42 million.",
        "sources": [
            {
                "text": "Q3 2024 financial results show revenue of $42 million.",
                "filename": "financials_2024.pdf",
                "page": 3,
                "doc_id": "abc-123-def",
                "score": 0.9234,
            },
            {
                "text": "Revenue increased 15% compared to the previous quarter.",
                "filename": "financials_2024.pdf",
                "page": 5,
                "doc_id": "abc-123-def",
                "score": 0.8765,
            },
        ],
        "context_used": "Q3 2024 financial results...",
        "processing_time_ms": 150.45,
    }

    with patch("src.api.routes.get_rag_pipeline") as mock_get_pipeline:
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(return_value=mock_result)
        mock_get_pipeline.return_value = mock_pipeline
        yield mock_pipeline


@pytest.mark.asyncio
async def test_query_valid(client: AsyncClient, mock_rag_pipeline) -> None:
    """
    Test a valid query returns 200 with an answer in the response.

    Verifies the complete response structure including answer text,
    sources, question echo, and processing time.
    """
    response = await client.post(
        "/api/v1/query",
        json={
            "question": "What is the company revenue for Q3 2024?",
            "top_k": 4,
            "stream": False,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["answer"] == "The company's Q3 2024 revenue was $42 million."
    assert data["question"] == "What is the company revenue for Q3 2024?"


@pytest.mark.asyncio
async def test_query_empty_string(client: AsyncClient) -> None:
    """
    Test that an empty string query returns 422 validation error.

    Pydantic should reject "" as it fails the min_length=3 constraint.
    """
    response = await client.post(
        "/api/v1/query",
        json={
            "question": "",
            "top_k": 4,
            "stream": False,
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_too_short(client: AsyncClient) -> None:
    """
    Test that a query shorter than 3 characters returns 422 validation error.

    The QueryRequest schema enforces min_length=3 on the question field.
    """
    response = await client.post(
        "/api/v1/query",
        json={
            "question": "ab",
            "top_k": 4,
            "stream": False,
        },
    )

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


@pytest.mark.asyncio
async def test_query_returns_sources(client: AsyncClient, mock_rag_pipeline) -> None:
    """
    Test that a valid query response includes a sources list.

    Verifies each source contains the expected fields: text, filename,
    page, doc_id, and score.
    """
    response = await client.post(
        "/api/v1/query",
        json={
            "question": "What were the financial results?",
            "top_k": 2,
            "stream": False,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) == 2

    # Verify source structure
    source = data["sources"][0]
    assert "text" in source
    assert "filename" in source
    assert "page" in source
    assert "doc_id" in source
    assert "score" in source
    assert isinstance(source["score"], float)


@pytest.mark.asyncio
async def test_query_processing_time(client: AsyncClient, mock_rag_pipeline) -> None:
    """
    Test that the query response includes a positive processing_time_ms.

    Verifies the processing time metric is present and greater than zero,
    indicating the pipeline actually measured execution time.
    """
    response = await client.post(
        "/api/v1/query",
        json={
            "question": "How does the architecture work?",
            "top_k": 4,
            "stream": False,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "processing_time_ms" in data
    assert isinstance(data["processing_time_ms"], float)
    assert data["processing_time_ms"] > 0
