from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Smart Doc Q&A API"
    VERSION: str = "0.1.0"

    # LLM
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen3.5:9b"
    EMBEDDING_MODEL: str = "nomic-embed-text"

    # Vector Store
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    RETRIEVER_K: int = 6

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()