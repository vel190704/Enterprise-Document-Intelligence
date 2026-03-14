"""
Pydantic request and response schemas for Enterprise Document Intelligence API.

Defines all data validation models using Pydantic v2. Request models enforce
input constraints (min lengths, value ranges), and response models provide
structured, type-safe API output shapes.
"""

from typing import Optional

from pydantic import BaseModel, Field


# ============================================================
# REQUEST MODELS
# ============================================================


class QueryRequest(BaseModel):
    """
    Request body for the POST /query endpoint.

    Validates that the question has a minimum length and constrains
    the top_k retrieval parameter to a sensible range.
    """

    question: str = Field(
        ...,
        min_length=3,
        description="The natural language question to ask against uploaded documents.",
        examples=["What is the company's revenue for Q3 2024?"],
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of relevant document chunks to retrieve (1-20).",
    )
    stream: bool = Field(
        default=False,
        description="If true, stream the answer tokens via Server-Sent Events.",
    )


# ============================================================
# RESPONSE MODELS
# ============================================================


class UploadResponse(BaseModel):
    """
    Response body for a successful document upload.

    Contains the assigned document ID, original filename, number of
    chunks created during ingestion, and the file size.
    """

    doc_id: str = Field(..., description="Unique document identifier (UUID4).")
    filename: str = Field(..., description="Original uploaded filename.")
    chunks_created: int = Field(..., description="Number of text chunks generated.")
    file_size_kb: float = Field(..., description="File size in kilobytes.")
    status: str = Field(default="success", description="Operation status.")
    message: str = Field(
        default="Document uploaded and indexed successfully.",
        description="Human-readable status message.",
    )


class SourceChunk(BaseModel):
    """
    A single source chunk returned alongside a query answer.

    Represents one of the retrieved context passages used to generate
    the answer, with its origin metadata and relevance score.
    """

    text: str = Field(..., description="The text content of the chunk.")
    filename: str = Field(..., description="Source document filename.")
    page: Optional[int] = Field(
        default=None,
        description="Page number in the source document (null for non-PDF files).",
    )
    doc_id: str = Field(..., description="Source document unique identifier.")
    score: float = Field(..., description="Cosine similarity score (0.0 to 1.0).")


class QueryResponse(BaseModel):
    """
    Response body for a successful non-streaming query.

    Contains the LLM-generated answer grounded in the retrieved context,
    the source chunks used, and performance metrics.
    """

    answer: str = Field(..., description="The LLM-generated answer.")
    sources: list[SourceChunk] = Field(
        default_factory=list,
        description="Source chunks used to generate the answer.",
    )
    question: str = Field(..., description="The original question that was asked.")
    processing_time_ms: float = Field(
        ..., description="Total pipeline processing time in milliseconds."
    )


class DocumentInfo(BaseModel):
    """
    Summary information for a single indexed document.

    Used in the document listing endpoint to show what has been uploaded
    and how many chunks each document produced.
    """

    doc_id: str = Field(..., description="Unique document identifier.")
    filename: str = Field(..., description="Original filename.")
    chunk_count: int = Field(..., description="Number of indexed chunks.")
    uploaded_at: str = Field(
        ..., description="ISO 8601 timestamp of when the document was uploaded."
    )


class DocumentListResponse(BaseModel):
    """
    Response body for the GET /documents endpoint.

    Returns a list of all indexed documents with their metadata.
    """

    documents: list[DocumentInfo] = Field(
        default_factory=list,
        description="List of indexed documents.",
    )
    total: int = Field(..., description="Total number of unique documents.")


class DeleteResponse(BaseModel):
    """
    Response body for a successful document deletion.

    Confirms which document was deleted and the operation status.
    """

    doc_id: str = Field(..., description="Deleted document identifier.")
    filename: str = Field(default="unknown", description="Deleted document filename.")
    status: str = Field(default="success", description="Operation status.")
    message: str = Field(
        default="Document deleted successfully.",
        description="Human-readable status message.",
    )


class HealthResponse(BaseModel):
    """
    Response body for the GET /health endpoint.

    Reports the operational status of all system components.
    """

    status: str = Field(..., description="Overall system status ('healthy' or 'degraded').")
    ollama_connected: bool = Field(
        ..., description="Whether the Ollama LLM server is reachable."
    )
    faiss_loaded: bool = Field(
        ..., description="Whether the FAISS vector index is initialized."
    )
    model: str = Field(..., description="Configured Ollama LLM model name.")
    embedding_model: str = Field(
        ..., description="Configured embedding model name."
    )
    total_documents: int = Field(
        ..., description="Number of unique documents in the index."
    )


class ErrorResponse(BaseModel):
    """
    Structured error response returned for all API errors.

    Provides a machine-readable error type, human-readable detail message,
    and the HTTP status code for client-side error handling.
    """

    error: str = Field(..., description="Machine-readable error type.")
    detail: str = Field(..., description="Human-readable error description.")
    status_code: int = Field(..., description="HTTP status code.")
