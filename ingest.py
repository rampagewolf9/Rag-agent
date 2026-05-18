import os
import uuid
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

load_dotenv()

# 1. Setup Nomic Embeddings (Local)
base_embeddings = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1.5",
    model_kwargs={'trust_remote_code': True}
)

# Wrapper to ensure 512 dimensions for your Index
def get_nomic_512(text, is_document=True):
    prefix = "search_document: " if is_document else "search_query: "
    vector = base_embeddings.embed_query(prefix + text)
    return vector[:512]

# 2. Initialize Pinecone Client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("INDEX_NAME"))

def run_ingestion():
    pdf_path = "./data/doc.pdf"
    if not os.path.exists(pdf_path):
        print("❌ Error: doc.pdf not found in /data folder.")
        return

    print(f"📄 Loading {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    data = loader.load()

    print("✂️ Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)

    print(f"🚀 Upserting {len(chunks)} vectors directly to Pinecone...")
    
    vectors_to_upsert = []
    for i, chunk in enumerate(chunks):
        # Generate the 512-dim vector
        v = get_nomic_512(chunk.page_content)
        
        # Prepare the record for Pinecone
        vectors_to_upsert.append({
            "id": f"doc-{uuid.uuid4()}",
            "values": v,
            "metadata": {
                "text": chunk.page_content,
                "source": "doc.pdf",
                "page": chunk.metadata.get("page", 0)
            }
        })

    # Pinecone upsert (Standard SDK)
    index.upsert(vectors=vectors_to_upsert)
    print("✅ Ingestion Complete! Check your dashboard.")

if __name__ == "__main__":
    run_ingestion()