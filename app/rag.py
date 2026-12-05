import logging, os, time, uuid
from functools import lru_cache
import httpx
from groq import Groq
from prometheus_client import Counter, Histogram
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from app import config

logger = logging.getLogger(__name__)

# ---------- Prometheus metrics ----------
STAGE_SECONDS = Histogram(
    "rag_stage_seconds", "Time spent in each RAG stage", ["stage"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 30, 60),
)
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens used", ["type"])
LLM_ERRORS = Counter("rag_llm_errors_total", "Failed LLM API calls")
ABSTENTIONS = Counter("rag_abstentions_total", "Questions abstained by threshold")


@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(config.EMBEDDING_MODEL)


def get_qdrant():
    return QdrantClient(url=config.QDRANT_URL, timeout=10)


def ensure_collection():
    client = get_qdrant()

    if not client.collection_exists(config.COLLECTION_NAME):
        client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
            shard_number=4,
            replication_factor=2
        )

    return client


def embed_query(question: str):
    url = os.getenv("EMBEDDING_URL")
    if not url:
        return get_embedder().encode(question, normalize_embeddings=True).tolist()

    with httpx.Client(timeout=10, transport=httpx.HTTPTransport(retries=2)) as client:
        response = client.post(f"{url}/embed", json={"text": question})
        response.raise_for_status()
        return response.json()["vector"]


def retrieve(question: str, top_k: int | None = None):
    url = os.getenv("RETRIEVAL_URL")
    if url:
        with STAGE_SECONDS.labels("retrieval_service").time():
            with httpx.Client(timeout=15, transport=httpx.HTTPTransport(retries=2)) as http:
                response = http.post(f"{url}/retrieve", json={"question": question, "top_k": top_k})
                response.raise_for_status()
                return response.json()["hits"]

    with STAGE_SECONDS.labels("embedding").time():
        vector = embed_query(question)

    client = get_qdrant()

    with STAGE_SECONDS.labels("retrieval").time():
        result = client.query_points(
            collection_name=config.COLLECTION_NAME,
            query=vector,
            limit=top_k or config.TOP_K,
            with_payload=True
        ).points

    return [{"score": float(p.score), "text": p.payload.get("text", ""),
             "source": p.payload.get("source", "unknown"), "page": p.payload.get("page", 0),
             "document_id": p.payload.get("document_id", "unknown")} for p in result]


def generate_answer(question: str, context: str):
    url = os.getenv("GENERATION_URL")
    if url:
        with STAGE_SECONDS.labels("generation_service").time():
            with httpx.Client(timeout=85, transport=httpx.HTTPTransport(retries=2)) as http:
                response = http.post(f"{url}/generate", json={"question": question, "context": context})
                response.raise_for_status()
                return response.json()["answer"]

    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    client = Groq(api_key=config.GROQ_API_KEY, timeout=30.0, max_retries=2)

    with STAGE_SECONDS.labels("llm").time(), LLM_ERRORS.count_exceptions():
        completion = client.chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer only from the supplied insurance policy context. If the context does not contain the answer, say you cannot determine it from the provided documents. Cite sources using [Source: filename, page: number]. Do not invent coverage, exclusions, eligibility rules or claim requirements."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ])

    LLM_TOKENS.labels("input").inc(completion.usage.prompt_tokens)
    LLM_TOKENS.labels("output").inc(completion.usage.completion_tokens)
    return completion.choices[0].message.content


@STAGE_SECONDS.labels("total").time()
def answer_question(question: str, request_id: str | None = None):
    start = time.perf_counter()
    request_id = request_id or str(uuid.uuid4())
    hits = retrieve(question)
    relevant = [h for h in hits if h["score"] >= config.SIMILARITY_THRESHOLD]

    if not relevant:
        ABSTENTIONS.inc()
        return {"answer": "I cannot answer this from the available insurance policy documents.",
                "sources": [], "abstained": True,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "request_id": request_id}

    context = "\n\n".join(f"[Source: {h['source']}, page: {h['page']}]\n{h['text']}" for h in relevant)

    answer = generate_answer(question, context)

    elapsed = round((time.perf_counter() - start) * 1000, 2)
    sources = [{"document": h["source"], "page": h["page"], "document_id": h["document_id"],
                "score": round(h["score"], 4)} for h in relevant]
    logger.info("query completed", extra={"request_id": request_id, "duration_ms": elapsed,
        "retrieved_document_ids": [s["document_id"] for s in sources]})

    return {"answer": answer, "sources": sources,
            "abstained": False, "latency_ms": elapsed, "request_id": request_id}