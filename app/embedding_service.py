import os
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
app = FastAPI(title="Embedding Service")
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class Text(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/embed")
def embed(body: Text):
    return {"vector": model.encode(body.text, normalize_embeddings=True).tolist()}