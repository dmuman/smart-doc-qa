import logging
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.session import get_db
from app.services.ingest_service import IngestService
from app.services.rag_service import RAGService

router = APIRouter()
logger = logging.getLogger(__name__)


def get_rag_service() -> RAGService:
    return RAGService()

def get_ingest_service() -> IngestService:
    return IngestService()

class QuestionRequest(BaseModel):
    telegram_id: str = Field(..., description="Unique ID of the Telegram user")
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
    service: RAGService = Depends(get_rag_service),
    db: AsyncSession = Depends(get_db)
):
    """
    Query the ingested documents using the RAG pipeline.
    """
    try:
        answer = await service.ask_question(
            question=request.question,
            model_name=request.model,
            telegram_id=request.telegram_id,
            db=db
        )
        return AnswerResponse(answer=answer, model_used=request.model)
    except (ConnectionError, TimeoutError) as e:
        logger.error(f"API Service connection failed: {e!s}")
        raise HTTPException(status_code=503, detail="AI Service is currently unavailable.")
    except Exception as e: # noqa: BLE001
        logger.error(f"API Error: {e!s}")
        raise HTTPException(status_code=500, detail="Internal server error during LLM generation.")

class UploadResponse(BaseModel):
    status: str
    message: str
    chunks_processed: int
    filename: str

@router.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    telegram_id: str = Form(..., description="Unique ID of the Telegram user"),
    file: UploadFile = File(...),
    service: IngestService = Depends(get_ingest_service),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a PDF document, checks for duplicates, and add to the RAG vector store.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        result = await service.process_pdf(file, db, telegram_id)

        
        return UploadResponse(
            status=result["status"],
            message=result["message"],
            chunks_processed=result["chunks_processed"],
            filename=file.filename
        )
    except Exception as e: # noqa: BLE001
        logger.error(f"Failed to ingest document: {e!s}")
        raise HTTPException(status_code=500, detail="Failed to process the document.")
    