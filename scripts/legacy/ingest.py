import pypdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

FILE_PATH = "transformers.pdf"

print("1. Reading PDF...")

docs = []

with open(FILE_PATH, "rb") as file:
    reader = pypdf.PdfReader(file)
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            doc = Document(
                page_content=text,
                metadata={"page": i + 1, "source": FILE_PATH}
            )
            docs.append(doc)

print(f"Pages read: {len(docs)}")

print("2. Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)
print(f"Document split into {len(chunks)} chunks.")

print("3. Creating vectors and saving them in ChromaDB...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Done!")