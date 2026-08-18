import sys

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

question = sys.argv[1] if len(sys.argv) > 1 else "What is this document about?"
model_parameters = sys.argv[2] if len(sys.argv) > 2 else "4"
model_name = f"qwen3.5:{model_parameters}b"

print(f"1. Connecting to the DB and LLM ({model_name})...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model=model_name)

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(search_kwargs={"k": 6})

print("2. Forming the logic (chain)...")
template = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 

Context: {context}

Question: {question}

Answer:"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    print("\n" + "-"*20 + " DEBUG: FOUND CONTEXT " + "-"*20)
    for i, doc in enumerate(docs):
        print(f"--- Chunk {i+1} (Page {doc.metadata.get('page', 'Unknown')}):")
        print(doc.page_content.strip()[:150] + "...\n")
    print("-"*66 + "\n")
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print(f"\nQuestion: {question}\nFinding an answer...\n")
print("="*40)

response = rag_chain.invoke(question)
print(response)

print("="*40)