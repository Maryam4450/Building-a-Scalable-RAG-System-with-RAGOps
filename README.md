# Insurance Policy RAG — MLOps Assignment 03

A scalable Retrieval-Augmented Generation (RAG) system for answering questions from insurance policy PDFs using vector search, LLM-based response generation, Docker Compose, and monitoring tools.

## 1. Prerequisites

- Windows 11
- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- Docker Desktop with WSL2 backend
- Groq API key
- Insurance policy PDF files in `data/policies/`

## 2. Local Development Setup

Create and activate the project environment:

```powershell
uv python install 3.11
uv sync
```

Create the environment file:

```powershell
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

## 3. Docker Deployment

The complete application is deployed using Docker Compose.

Build the Docker images:

```powershell
docker compose build
```

Start all services:

```powershell
docker compose up -d
```

Check running containers:

```powershell
docker ps
```

## 4. PDF Ingestion

PDF ingestion runs as a separate offline workload.

Place PDF files inside:

```text
data/policies/
```

Run the ingestion worker:

```powershell
docker compose --profile ingestion run --rm ingestion
```

The ingestion process extracts text, creates chunks, generates embeddings, and stores vectors in Qdrant.

Content hashes help prevent duplicate indexing when documents are ingested again.

Tesseract OCR is installed in the Docker image to support scanned PDFs.

## 5. Application Access

| Component | URL |
|---|---|
| RAG API | http://localhost:8080 |
| Swagger API Documentation | http://localhost:8080/docs |
| Qdrant Dashboard | http://localhost:6333/dashboard |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| Loki | http://localhost:3100 |

Use Swagger UI to test the `/ask` endpoint.

Example request:

```json
{
  "question": "Does motor insurance cover flooding?"
}
```

## 6. System Architecture

### API Load Balancing
- Two stateless API replicas (`api1` and `api2`).
- Nginx distributes incoming requests between the API replicas.
- Both replicas access the Qdrant load-balancing endpoint.

### Vector Database
- Two Qdrant nodes (`qdrant1` and `qdrant2`).
- Separate persistent Docker volumes.
- Qdrant cluster configuration supports distributed operation.
- Sharding and replication settings are configured in the collection.

### Offline and Online Workloads
- PDF ingestion runs separately from online API requests.
- Online query services remain separate from the ingestion worker.
- New PDFs can be ingested without manually running ingestion inside an API replica.

### Monitoring
- Prometheus collects application metrics.
- Grafana provides monitoring dashboards.
- Loki stores application logs.
- Promtail collects and forwards logs to Loki.

### Reliability
- Health checks monitor service availability.
- API and database connections use timeouts.
- Bounded retries are configured for LLM requests.
- Environment variables are used to manage API keys and configuration.

## 7. Stopping and Restarting the System

Stop all services:

```powershell
docker compose down
```

Start the system again:

```powershell
docker compose up -d
```

**Important:** Do not use `docker compose down -v` unless you intentionally want to delete persistent Docker volumes.

## 8. Load Testing

Locust is used to evaluate system performance under concurrent user requests.

Run load tests using the provided configuration in:

```text
loadtest/locustfile.py
```

Record actual throughput, response time, and failure rate in the assignment report. Do not use fabricated performance metrics.

## 9. Security Notes

- Keep API keys in `.env`.
- Never commit `.env` to GitHub.
- Use `.env.example` to document required environment variables.
- Do not expose internal service ports unnecessarily in production.