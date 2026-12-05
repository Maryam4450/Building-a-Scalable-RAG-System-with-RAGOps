from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
from app.logging_config import configure_logging
from app.rag import retrieve

configure_logging()
app = FastAPI(title="Retrieval Service")
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class Query(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/retrieve")
def search(body: Query):
    return {"hits": retrieve(body.question, body.top_k)}