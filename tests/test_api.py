from unittest.mock import ANY, AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app

pytestmark = pytest.mark.asyncio

@pytest.fixture
def mock_rag_service():
    """
    Mocks the RAGService.ask_question method.
    """
    with patch("app.api.routes.RAGService.ask_question", new_callable=AsyncMock) as mock:
        mock.return_value = "This is a mocked LLM response."
        yield mock

async def test_ask_endpoint_default_model(mock_rag_service):
    """
    Test standard valid request for 4b model.
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/api/v1/ask", json={
            "telegram_id": "test_user_123",
            "question": "What is the architecture of transformers?"
        })

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a mocked LLM response."
    assert data["model_used"] == "qwen3.5:4b"

    mock_rag_service.assert_called_once_with(
        question="What is the architecture of transformers?",
        model_name="qwen3.5:4b",
        telegram_id="test_user_123",
        db=ANY
    )

async def test_ask_endpoint_9b_model(mock_rag_service):
    """
    Test standard valid request for 9b model.
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/api/v1/ask", json={
            "telegram_id": "test_user_123",
            "question": "Explain complex technical concepts.",
            "model": "qwen3.5:9b"
        })

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a mocked LLM response."
    assert data["model_used"] == "qwen3.5:9b"

    mock_rag_service.assert_called_once_with(
        question="Explain complex technical concepts.",
        model_name="qwen3.5:9b",
        telegram_id="test_user_123",
        db=ANY
    )

async def test_ask_endpoint_invalid_model(mock_rag_service):
    """
    Test validation error with unsupported model.
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/api/v1/ask", json={
            "telegram_id": "test_user_123",
            "question": "How are you?",
            "model": "gpt-4"
        })
    
    assert response.status_code == 422
    mock_rag_service.assert_not_called()

async def test_ask_endpoint_short_question(mock_rag_service):
    """
    Test validation with the question too short.
    """
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/api/v1/ask", json={
            "telegram_id": "test_user_123",
            "question": "Hi"
        })
    
    assert response.status_code == 422
    mock_rag_service.assert_not_called()
    