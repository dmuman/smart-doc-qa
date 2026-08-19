import hashlib
import logging
import os
import tempfile

import pypdf
from fastapi import UploadFile
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.database.models import Document as DBDocument
from app.database.models import User
from app.database.vector_store import get_vector_store

logger = logging.getLogger(__name__)

class IngestService:
    def __init__(self):
        self.vectore_store = get_vector_store()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

    async def process_pdf(self, file: UploadFile, db: AsyncSession, telegram_id: str) -> dict:
        """
        Processes a PDF, checks for duplicates using SHA-256, 
        saves metadata to PostgreSQL, and vectors to ChromaDB.
        """
        result = await db.execute(select(User).where(User.telegram_id == telegram_id))
        user = result.scalar_one_or_none()

        if not user:
            user = User(telegram_id=telegram_id)
            db.add(user)
            await db.commit()
            await db.refresh(user)

        file_hash = hashlib.sha256()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            file_hash.update(content)
            tmp.write(content)
            tmp_path = tmp.name

        file_hash_hex = file_hash.hexdigest()

        try:
            doc_query = await db.execute(
                select(DBDocument).where(
                    DBDocument.file_hash == file_hash_hex,
                    DBDocument.user_id == user.id
                )
            )
            existing_doc = doc_query.scalar_one_or_none()

            if existing_doc:
                logger.info(f"Duplicate found for {file.filename} (User: {telegram_id})")
                return {
                    "status": "skipped",
                    "message": "File already exists for this user.",
                    "chunks_processed": existing_doc.chunks_count
                }

            logger.info(f"Extracting text from {file.filename}")
            docs = []
            with open(tmp_path, "rb") as f: # noqa: ASYNC230
                reader = pypdf.PdfReader(f)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text:
                        docs.append(
                            Document(
                                page_content=text,
                                metadata={"page": i + 1, "source": file.filename}
                            )
                        )

            chunks = self.text_splitter.split_documents(docs)
            chunks_count = len(chunks)

            new_doc = DBDocument(
                file_hash=file_hash_hex,
                filename=file.filename,
                chunks_count=chunks_count,
                user_id=user.id
            )
            db.add(new_doc)
            await db.commit()
            await db.refresh(new_doc)

            for chunk in chunks:
                chunk.metadata["user_id"] = user.id
                chunk.metadata["document_id"] = new_doc.id

            self.vectore_store.add_documents(chunks)

            return {
                "status": "processed",
                "message": "Document successfully ingested and vectorized.",
                "chunks_processed": chunks_count
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)