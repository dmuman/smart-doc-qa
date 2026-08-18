from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.core.config import settings


def get_vector_store() -> Chroma:
    """
    Initializes and returns the ChromaDB vector store instance.
    """
    embeddings = OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL
    )

    vector_store = Chroma(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        embedding_function=embeddings
    )

    return vector_store