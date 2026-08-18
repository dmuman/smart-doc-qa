import logging
import os
import tempfile

import pypdf
from fastapi import UploadFile
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.database.vector_store import get_vector_store

logger = logging.getLogger(__name__)

class IngestService:
    def __init__(self):
        self.vectore_store = get_vector_store()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

    async def process_pdf(self, file: UploadFile) -> int:
        """
        Saves the uploaded file temporarily, extracts text,
        splits it into chunks, and saves embeddings to ChromaDB.
        Returns the number of chunks created.
        """
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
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
            logger.info(f"Split {file.filename} into {len(chunks)} chunks. Generating vectors...")

            self.vectore_store.add_documents(chunks)

            return len(chunks)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)