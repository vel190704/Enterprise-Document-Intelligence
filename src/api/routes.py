"""
API route definitions for Enterprise Document Intelligence.

Defines all REST endpoints for document upload, querying, listing,
deletion, and health checking. Each route handles input validation,
delegates to the appropriate service layer, and returns structured
Pydantic response models.
"""

import json
import time
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    UploadResponse,
)
from src.config.settings import get_settings
from src.embeddings.embedding_model import get_embedding_model
from src.ingestion.document_loader import load_document
from src.ingestion.text_splitter import split_segments
from src.llm.ollama_client import get_ollama_client
from src.rag.rag_pipeline import get_rag_pipeline
from src.utils.file_handler import (
    delete_document_file,
    save_uploaded_file,
)
from src.utils.logger import logger
from src.vectorstore.faiss_store import get_faiss_store

router = APIRouter(tags=["Enterprise Document Intelligence"])


# ============================================================
# POST /upload
# ============================================================


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload a document for indexing",
    description="Accepts PDF, DOCX, or TXT files (max 50 MB). Parses, chunks, "
    "embeds, and indexes the document into the FAISS vector store.",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file type or empty file"},
        413: {"model": ErrorResponse, "description": "File too large"},
        500: {"model": ErrorResponse, "description": "Internal processing error"},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT file to upload"),
) -> UploadResponse:
    """
    Upload and index a document into the RAG system.

    Flow: validate -> save to disk -> parse text -> split into chunks
    -> generate embeddings -> store in FAISS index.

    Args:
        file: The uploaded file (multipart/form-data).

    Returns:
        UploadResponse with doc_id, filename, chunks_created, and file_size_kb.
    """
    saved_info: dict[str, str] | None = None

    try:
        # Step 1: Save uploaded file (validates extension + size internally)
        saved_info = await save_uploaded_file(file)
        doc_id = saved_info["doc_id"]
        filename = saved_info["filename"]
        file_path = saved_info["file_path"]

        logger.info(
            "Processing upload | doc_id={} filename={}", doc_id, filename
        )

        # Step 2: Load and parse the document
        segments = load_document(file_path, doc_id)

        if not segments:
            raise ValueError(
                f"No text content could be extracted from '{filename}'. "
                "The file may be empty or contain only images."
            )

        # Step 3: Split into chunks
        chunks = split_segments(segments)

        if not chunks:
            raise ValueError(
                f"Text splitting produced no chunks for '{filename}'."
            )

        # Step 4: Generate embeddings
        embedding_model = get_embedding_model()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedding_model.encode(texts)

        # Step 5: Prepare metadata (include text for retrieval display)
        metadata_list: list[dict[str, Any]] = []
        for chunk in chunks:
            meta = {**chunk["metadata"], "text": chunk["text"]}
            metadata_list.append(meta)

        # Step 6: Add to FAISS index
        store = get_faiss_store()
        chunks_added = store.add_documents(embeddings, metadata_list)

        # Calculate file size in KB
        import os
        file_size_bytes = os.path.getsize(file_path)
        file_size_kb = round(file_size_bytes / 1024, 2)

        logger.info(
            "Upload complete | doc_id={} filename={} chunks={}",
            doc_id,
            filename,
            chunks_added,
        )

        return UploadResponse(
            doc_id=doc_id,
            filename=filename,
            chunks_created=chunks_added,
            file_size_kb=file_size_kb,
            status="success",
            message="Document uploaded and indexed successfully.",
        )

    except ValueError as e:
        # Cleanup saved file on validation errors
        if saved_info:
            delete_document_file(saved_info["doc_id"])

        error_msg = str(e)
        logger.warning("Upload validation error | error={}", error_msg)

        # Determine appropriate status code
        if "not supported" in error_msg.lower() or "file type" in error_msg.lower():
            status_code = 400
        elif "exceeds" in error_msg.lower() or "size" in error_msg.lower():
            status_code = 413
        elif "empty" in error_msg.lower() or "no text" in error_msg.lower():
            status_code = 400
        else:
            status_code = 400

        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(
                error="upload_error",
                detail=error_msg,
                status_code=status_code,
            ).model_dump(),
        )

    except Exception as e:
        # Cleanup saved file on unexpected errors
        if saved_info:
            delete_document_file(saved_info["doc_id"])

        logger.error("Upload failed | error={}", str(e))

        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=f"Failed to process document: {e}",
                status_code=500,
            ).model_dump(),
        )


# ============================================================
# POST /query
# ============================================================


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the document knowledge base",
    description="Ask a natural language question against the indexed documents. "
    "Returns an LLM-generated answer grounded in the retrieved context.",
    responses={
        400: {"model": ErrorResponse, "description": "Empty or invalid query"},
        500: {"model": ErrorResponse, "description": "LLM or retrieval error"},
    },
)
async def query_documents(
    request: QueryRequest,
) -> QueryResponse | StreamingResponse:
    """
    Process a natural language query against the indexed document corpus.

    For non-streaming requests, returns a complete QueryResponse.
    For streaming requests, returns a StreamingResponse with SSE tokens.

    Args:
        request: The QueryRequest containing question, top_k, and stream flag.

    Returns:
        QueryResponse or StreamingResponse depending on the stream flag.
    """
    try:
        pipeline = get_rag_pipeline()

        if request.stream:
            # Streaming mode — return Server-Sent Events
            async def event_generator():
                """Generate SSE events from the RAG pipeline stream."""
                try:
                    async for token in pipeline.run_stream(
                        question=request.question,
                        top_k=request.top_k,
                    ):
                        data = json.dumps({"token": token})
                        yield f"data: {data}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    error_data = json.dumps({"error": str(e)})
                    yield f"data: {error_data}\n\n"

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # Non-streaming mode — return complete response
        start_time = time.perf_counter()
        result = await pipeline.run(
            question=request.question,
            top_k=request.top_k,
        )
        processing_time_ms = (time.perf_counter() - start_time) * 1000

        # Build source chunks
        sources = [
            SourceChunk(
                text=src.get("text", ""),
                filename=src.get("filename", "unknown"),
                page=src.get("page"),
                doc_id=src.get("doc_id", "unknown"),
                score=src.get("score", 0.0),
            )
            for src in result.get("sources", [])
        ]

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            question=request.question,
            processing_time_ms=round(processing_time_ms, 2),
        )

    except ValueError as e:
        logger.warning("Query validation error | error={}", str(e))
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="query_error",
                detail=str(e),
                status_code=400,
            ).model_dump(),
        )

    except RuntimeError as e:
        logger.error("Query processing error | error={}", str(e))

        if "ollama" in str(e).lower():
            status_code = 500
            error_type = "llm_error"
        elif "faiss" in str(e).lower() or "index" in str(e).lower():
            status_code = 404
            error_type = "index_error"
        else:
            status_code = 500
            error_type = "internal_error"

        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(
                error=error_type,
                detail=str(e),
                status_code=status_code,
            ).model_dump(),
        )

    except Exception as e:
        logger.error("Unexpected query error | error={}", str(e))
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=f"Failed to process query: {e}",
                status_code=500,
            ).model_dump(),
        )


# ============================================================
# GET /documents
# ============================================================


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all indexed documents",
    description="Returns a list of all documents that have been uploaded and "
    "indexed, with their chunk counts and upload timestamps.",
)
async def list_documents() -> DocumentListResponse:
    """
    List all documents currently indexed in the FAISS store.

    Returns:
        DocumentListResponse with a list of DocumentInfo objects.
    """
    try:
        store = get_faiss_store()
        raw_docs = store.list_documents()

        documents = [
            DocumentInfo(
                doc_id=doc["doc_id"],
                filename=doc["filename"],
                chunk_count=doc["chunk_count"],
                uploaded_at=doc["uploaded_at"],
            )
            for doc in raw_docs
        ]

        logger.debug("Documents listed | total={}", len(documents))

        return DocumentListResponse(
            documents=documents,
            total=len(documents),
        )

    except Exception as e:
        logger.error("Failed to list documents | error={}", str(e))
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=f"Failed to list documents: {e}",
                status_code=500,
            ).model_dump(),
        )


# ============================================================
# DELETE /documents/{doc_id}
# ============================================================


@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    summary="Delete a document by ID",
    description="Removes a document and all its chunks from the FAISS index "
    "and deletes the physical file from disk.",
    responses={
        404: {"model": ErrorResponse, "description": "Document not found"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
)
async def delete_document(doc_id: str) -> DeleteResponse:
    """
    Delete a document from the index and disk by its unique ID.

    Args:
        doc_id: The UUID of the document to delete.

    Returns:
        DeleteResponse confirming the deletion.
    """
    try:
        store = get_faiss_store()

        # Look up filename before deletion for the response
        documents = store.list_documents()
        doc_info = next(
            (d for d in documents if d["doc_id"] == doc_id), None
        )

        if doc_info is None:
            logger.warning("Delete failed — document not found | doc_id={}", doc_id)
            return JSONResponse(
                status_code=404,
                content=ErrorResponse(
                    error="not_found",
                    detail=f"Document with ID '{doc_id}' not found in the index.",
                    status_code=404,
                ).model_dump(),
            )

        filename = doc_info.get("filename", "unknown")

        # Remove vectors from FAISS index
        removed_count = store.delete_by_doc_id(doc_id)

        # Remove physical file from disk
        delete_document_file(doc_id)

        logger.info(
            "Document deleted | doc_id={} filename={} chunks_removed={}",
            doc_id,
            filename,
            removed_count,
        )

        return DeleteResponse(
            doc_id=doc_id,
            filename=filename,
            status="success",
            message=f"Document '{filename}' deleted ({removed_count} chunks removed).",
        )

    except RuntimeError as e:
        logger.error("Delete error | doc_id={} error={}", doc_id, str(e))
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=str(e),
                status_code=500,
            ).model_dump(),
        )

    except Exception as e:
        logger.error("Unexpected delete error | doc_id={} error={}", doc_id, str(e))
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=f"Failed to delete document: {e}",
                status_code=500,
            ).model_dump(),
        )


# ============================================================
# GET /health
# ============================================================


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check system health",
    description="Reports the operational status of all system components "
    "including Ollama connectivity, FAISS index state, and model info.",
)
async def health_check() -> HealthResponse:
    """
    Check the health of all system components.

    Verifies Ollama connectivity, FAISS index status, and returns
    configuration info about the loaded models.

    Returns:
        HealthResponse with component status flags and metadata.
    """
    settings = get_settings()

    # Check Ollama connectivity
    ollama = get_ollama_client()
    ollama_connected = await ollama.health_check()

    # Check FAISS index status
    store = get_faiss_store()
    faiss_loaded = store.is_initialized

    # Count unique documents
    documents = store.list_documents()
    total_documents = len(documents)

    # Determine overall status
    if ollama_connected and faiss_loaded:
        status = "healthy"
    else:
        status = "degraded"

    logger.debug(
        "Health check | status={} ollama={} faiss={} docs={}",
        status,
        ollama_connected,
        faiss_loaded,
        total_documents,
    )

    return HealthResponse(
        status=status,
        ollama_connected=ollama_connected,
        faiss_loaded=faiss_loaded,
        model=settings.OLLAMA_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        total_documents=total_documents,
    )
