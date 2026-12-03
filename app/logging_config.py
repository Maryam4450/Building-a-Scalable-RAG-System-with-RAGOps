import json, logging, sys, time
class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "service": "rag-api", "level": record.levelname,
                   "message": record.getMessage()}
        for key in ("request_id", "duration_ms", "error", "retrieved_document_ids"):
            if hasattr(record, key): payload[key] = getattr(record, key)
        return json.dumps(payload)
def configure_logging():
    handler = logging.StreamHandler(sys.stdout); handler.setFormatter(JsonFormatter())
    root = logging.getLogger(); root.handlers = [handler]; root.setLevel(logging.INFO)
