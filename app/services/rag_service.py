import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

from app.core.config import settings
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
        - DO NOT make up information outside the context.

        Context: {context}

        Question: {question}

        Detailed Answer:"""
        self.prompt = ChatPromptTemplate.from_template(template)

    @staticmethod
    def _format_docs(docs) -> str:
        """Formats the documents for the prompt."""
        return "\n\n".join(doc.page_content for doc in docs)

    async def ask_question(self, question: str, model_name: str) -> str:
        """
        Asynchronously processes a question through the RAG pipeline.
        """
        try:
            logger.info(f"Processing question with {model_name}: {question}")

            llm = ChatOllama(
                model=model_name,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0
            )

            chain = (
                {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
                | self.prompt
                | llm
                | StrOutputParser()
            )

            response = await chain.ainvoke(question)
            return response
        except Exception as e:
            logger.error(f"Error during RAG execution: {e!s}")
            raise
