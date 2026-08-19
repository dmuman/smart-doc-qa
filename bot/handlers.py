import logging
import os

import aiofiles
import httpx
from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import CommandStart
from aiogram.types import Message

from bot.utils import format_for_telegram

router = Router()
logger = logging.getLogger(__name__)

API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")

@router.message(CommandStart())
async def cmd_start(message: Message):
    """
    Handles the /start command.
    """
    welcome_text = (
        "👋 Welcome to Smart Doc Assistant!\n\n"
        "1. Send me a **PDF file** to analyze.\n"
        "2. Ask me any **questions** about the documents you uploaded.\n\n"
        "Your files are private and securely isolated."
    )
    await message.answer(welcome_text, parse_mode="HTML")


@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    """
    Handles PDF uploads.
    """
    if not message.document.file_name.endswith('.pdf'):
        await message.answer("Please send a PDF file.")
        return

    processing_msg = await message.answer("Downloading and analyzing your PDF...")

    try:
        file = await bot.get_file(message.document.file_id)
        file_path = f"/tmp/{message.document.file_name}"
        await bot.download_file(file.file_path, destination=file_path)

        async with aiofiles.open(file_path, "rb") as f:
            file_bytes = await f.read()

        async with httpx.AsyncClient(timeout=120.0) as client:
            files = {"file": (message.document.file_name, file_bytes, "application/pdf")}
            data = {"telegram_id": str(message.from_user.id)}

            response = await client.post(f"{API_URL}/upload", files=files, data=data)

            response.raise_for_status()
            result = response.json()

            status = result.get('status', 'processed')
            if status == "skipped":
                await processing_msg.edit_text("File already exists in your library. You can ask questions!")
            else:
                chunks = result.get('chunks_processed', 0)
                await processing_msg.edit_text(f"Successfully analyzed! Created {chunks} knowledge chunks.\nAsk me a question!")

    except httpx.HTTPStatusError as e:
        await processing_msg.edit_text(f"Server Error: API returned {e.response.status_code}")
    except httpx.RequestError as e:
        logger.error(f"Network error during upload: {e!s}")
        await processing_msg.edit_text("Network error: Could not connect to API.")
    except TelegramAPIError as e:
        logger.error(f"Telegram API error: {e!s}")
        await processing_msg.edit_text("Failed to download file from Telegram.")
    except OSError as e:
        logger.error(f"File system error: {e!s}")
        await processing_msg.edit_text("File system error while processing.")
    finally:
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)


@router.message(F.text)
async def handle_question(message: Message):
    """
    Handles textual questions.
    """
    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

    thinking_msg = await message.answer("Thinking...")

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload = {
                "telegram_id": str(message.from_user.id),
                "question": message.text,
                "model": "qwen3.5:4b"
            }
            response = await client.post(f"{API_URL}/ask", json=payload)

            response.raise_for_status()
            result = response.json()

            raw_answer = result.get("answer", "No answer provided.")
            model_used = result.get("model_used", "unknown")

            safe_html_answer = format_for_telegram(raw_answer)
            final_text = f"{safe_html_answer}\n\n<i>[{model_used}]</i>"

            try:
                await thinking_msg.edit_text(final_text, parse_mode="HTML")
            except TelegramBadRequest as e:
                logger.warning(f"Telegram rejected HTML formatting: {e}")
                await thinking_msg.edit_text(raw_answer)

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 500:
            await thinking_msg.edit_text("Internal Server Error in RAG pipeline.")
        else:
            await thinking_msg.edit_text(f"Server returned status {e.response.status_code}")
    except httpx.RequestError as e:
        logger.error(f"Network error handling question: {e!s}")
        await thinking_msg.edit_text("Could not connect to the backend API.")
    except TelegramAPIError as e:
        logger.error(f"Telegram API error: {e!s}")
        await thinking_msg.edit_text("An error occurred while communicating with Telegram.")