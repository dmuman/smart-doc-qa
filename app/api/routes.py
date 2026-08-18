import logging
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.services.ingest_service import IngestService
from app.services.rag_service import RAGService

router = APIRouter()
logger = logging.getLogger(__name__)


def get_rag_service() -> RAGService:
    return RAGService()

def get_ingest_service() -> IngestService:
    return IngestService()

class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        description="The user's question for the RAG system."
    )
    model: Literal["qwen3.5:4b", "qwen3.5:9b"] = Field(
        default="qwen3.5:4b",
        description="The LLM to use for answer generation."
    )

class AnswerResponse(BaseModel):
    answer: str
    model_used: str

@router.post("/ask", response_model=AnswerResponse, tags=["RAG"])
async def ask_document(
    request: QuestionRequest,
    service: RAGService = Depends(get_rag_service)
):
    """
    Query the ingested documents using the RAG pipeline.
    """
    try:
        answer = await service.ask_question(
            request.question,
            model_name=request.model
        )
        return AnswerResponse(answer=answer, model_used=request.model)
    except (ConnectionError, TimeoutError) as e:
        logger.error(f"API Error: {e!s}")
        raise HTTPException(status_code=500, detail="AI Service is currently unavailable.")

class UploadResponse(BaseModel):
    message: str
    chunks_processed: int
    filename: str

@router.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    service: IngestService = Depends(get_ingest_service)
):
    """
    Upload a PDF document, extract text, and add to the RAG vector store.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        chunks_count = await service.process_pdf(file)
        return UploadResponse(
            message="Document successfully ingested and vectorized.",
            chunks_processed=chunks_count,
            filename=file.filename
        )
    except Exception as e: # noqa: BLE001
        logger.error(f"Failed to ingest document: {e!s}")
        raise HTTPException(status_code=500, detail="Failed to process the document.")
    