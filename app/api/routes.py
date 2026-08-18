import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.services.rag_service import RAGService

router = APIRouter()
logger = logging.getLogger(__name__)


def get_rag_service() -> RAGService:
    return RAGService()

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
    