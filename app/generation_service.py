from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
import logging
from app.logging_config import configure_logging
from app.rag import generate_answer

configure_logging()
log = logging.getLogger("generation")
app = FastAPI(title="Generation Service")
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class Prompt(BaseModel):
    question: str
    context: str


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/generate")
def generate(body: Prompt):
    try:
        return {"answer": generate_answer(body.question, body.context)}
    except Exception as exc:
        log.exception("generation failed: %s", exc)
        raise HTTPException(status_code=503, detail="LLM unavailable")
