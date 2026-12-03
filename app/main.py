import logging, time, uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator
from app.rag import answer_question, ensure_collection
from app.logging_config import configure_logging
configure_logging(); log = logging.getLogger("api")
app = FastAPI(title="Insurance Policy RAG API", version="1.0.0")
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
class Question(BaseModel): question: str = Field(min_length=3, max_length=2000)
@app.on_event("startup")
def startup():
    try: ensure_collection()
    except Exception: log.exception("Qdrant startup check failed")
@app.get("/health")
def health():
    try:
        from app.rag import get_qdrant

        get_qdrant().get_collections()

        return {
            "status": "healthy",
            "qdrant": "connected"
        }

    except Exception:
        log.exception("Health check failed")

        raise HTTPException(
            status_code=503,
            detail="Service dependency unavailable"
        )
@app.post("/ask")
def ask(body: Question):
    rid = str(uuid.uuid4()); start = time.perf_counter()
    try: return answer_question(body.question, rid)
    except Exception as exc:
        log.exception("query failed", extra={"request_id":rid,"duration_ms":round((time.perf_counter()-start)*1000,2),"error":str(exc)})
        raise HTTPException(status_code=503, detail="The RAG service is temporarily unavailable")
