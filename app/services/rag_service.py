import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.core.config import settings
from app.database.models import User
from app.database.vector_store import get_vector_store

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self):
        self.vector_store = get_vector_store()
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": settings.RETRIEVER_K}
        )

        template = """You are a Senior AI Assistant. 
        Use the following pieces of retrieved context to answer the user's question. 
        
        Guidelines:
        - Provide a DETAILED, comprehensive, and well-structured answer.
        - Use Markdown formatting (bullet points, bold text) for readability.
        - If the context doesn't contain the exact answer, explain what you DO know based on the context.
        - If the context is empty or you cannot find the answer in the context, strictly say: 'I couldn't find enough information in the uploaded documents to answer that.'
        - DO NOT make up information outside the context.
        - DO NOT leave the answer blank. DO NOT hallucinate.

        Context: {context}

        Question: {question}

        Detailed Answer:"""
        self.prompt = ChatPromptTemplate.from_template(template)

    @staticmethod
    def _format_docs(docs) -> str:
        """Formats the documents for the prompt."""
        return "\n\n".join(doc.page_content for doc in docs)

    async def ask_question(
            self,
            question: str,
            model_name: str,
            telegram_id: str,
            db: AsyncSession
        ) -> str:
        """
        Asynchronously processes a question through the RAG pipeline.
        Filters vectors by the user's ID for data isolation.
        """
        try:
            logger.info(f"Processing question with {model_name}: {question} for user {telegram_id}")

            result = await db.execute(select(User).where(User.telegram_id == telegram_id))
            user = result.scalar_one_or_none()

            if not user:
                return "You don't have any uploaded documents yet."

            user_retriever = self.vector_store.as_retriever(
                search_kwargs={
                    "k": settings.RETRIEVER_K,
                    "filter": {"user_id": user.id}
                }
            )

            # DEGUB
            retrieved_docs = await user_retriever.ainvoke(question)
            logger.info(f"=== DEBUG: Retrieved {len(retrieved_docs)} chunks from ChromaDB ===")
            if not retrieved_docs:
                logger.warning("No context found! The LLM has nothing to read.")
            # END DEBUG

            llm = ChatOllama(
                model=model_name,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0
            )

            chain = (
                {"context": user_retriever | self._format_docs, "question": RunnablePassthrough()}
                | self.prompt
                | llm
                | StrOutputParser()
            )

            response = await chain.ainvoke(question)
            return response
        except Exception as e:
            logger.error(f"Error during RAG execution: {e!s}")
            raise
