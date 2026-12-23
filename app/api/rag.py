import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

document_path = Path(__file__).resolve().parents[1] / "docs" / "python.txt"
documents = [
    Document(
        page_content=document_path.read_text(encoding="utf-8"),
        metadata={"source": str(document_path)},
    )
]

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = splitter.split_documents(documents)

print(f"Split document into {len(chunks)} chunks:")
for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}: {chunk.page_content!r}")
    print(f"Metadata: {chunk.metadata}")

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to generate embeddings.")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key,
    task_type="RETRIEVAL_DOCUMENT",
)
sample = chunks[:2]
vectors = embeddings_model.embed_documents([chunk.page_content for chunk in sample])

print(f"Generated {len(vectors)} embeddings for {len(sample)} sample chunks.")
print(f"Embedding dimension: {len(vectors[0]) if vectors else 0}")
