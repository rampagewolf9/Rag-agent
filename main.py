import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq # Direct SDK
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAG-Agent")

load_dotenv(override=True)

app = FastAPI(title="Mirobs Raw Groq RAG")

# 1. Setup Nomic (Local)
logger.info("Initializing Nomic...")
base_embeddings = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1.5",
    model_kwargs={'trust_remote_code': True}
)

# 2. Connect to Pinecone & Groq
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("INDEX_NAME"))
client = Groq(api_key=os.getenv("GROQ_API_KEY")) # Your snippet logic

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_pdf(request: QuestionRequest):
    try:
        # A. Vectorize & Search
        query_vector = base_embeddings.embed_query(f"search_query: {request.question}")[:512]
        results = index.query(vector=query_vector, top_k=3, include_metadata=True)
        
        context_chunks = [res['metadata']['text'] for res in results['matches'] if 'text' in res['metadata']]
        context = "\n---\n".join(context_chunks)

        # B. Define the Generator for Streaming
        def stream_groq():
            completion = client.chat.completions.create(
                model="llama-3.1-8b-instant", # Faster, higher limits
                messages=[
                    {
                        "role": "system", 
                        "content": f"Answer based on this context: {context}"
                    },
                    {
                        "role": "user", 
                        "content": request.question
                    }
                ],
                temperature=1,
                max_completion_tokens=1024,
                top_p=1,
                stream=True,
                stop=None
            )
            for chunk in completion:
                content = chunk.choices[0].delta.content or ""
                yield content

        return StreamingResponse(stream_groq(), media_type="text/plain")

    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)