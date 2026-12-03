FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml .python-version ./
RUN uv sync --no-dev --no-install-project
COPY app ./app
COPY ingestion ./ingestion
COPY data ./data
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
