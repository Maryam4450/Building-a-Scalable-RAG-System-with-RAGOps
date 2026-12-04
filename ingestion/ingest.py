
import hashlib
import io
import logging
import shutil
import sys
import uuid
from pathlib import Path

import fitz
import pytesseract
from PIL import Image
from qdrant_client import models

from app.config import COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from app.rag import get_embedder, ensure_collection


# Find Tesseract inside the Linux Docker container
tesseract_path = shutil.which("tesseract")

if not tesseract_path:
    raise RuntimeError("Tesseract OCR is not installed in this container.")

pytesseract.pytesseract.tesseract_cmd = tesseract_path

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ingestion")


def chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text.strip():
        return []

    # character positions (start, end) of every token
    offsets = get_embedder().tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False,
    )["offset_mapping"]

    step = max(1, size - overlap)
    result = []

    for i in range(0, len(offsets), step):
        window = offsets[i:i + size]
        result.append(text[window[0][0]:window[-1][1]])

        if i + size >= len(offsets):
            break

    return result


def extract_page_text(page):
    """
    Extract text normally.
    If the page is image-based, use Tesseract OCR.
    """

    text = page.get_text("text").strip()

    if not text:
        log.info("Using Tesseract OCR for scanned page %s", page.number + 1)

        pix = page.get_pixmap(dpi=300)

        image = Image.open(
            io.BytesIO(pix.tobytes("png"))
        ).convert("RGB")

        text = pytesseract.image_to_string(
            image,
            lang="eng"
        ).strip()

    return text


def ingest_file(path: Path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    client = ensure_collection()

    existing = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=digest)
                )
            ]
        ),
        limit=1,
        with_payload=True
    )[0]

    if existing:
        log.info("Duplicate document skipped: %s", path.name)
        return 0

    doc = fitz.open(path)
    points = []

    for page_no, page in enumerate(doc, start=1):

        text = extract_page_text(page)

        if not text:
            log.warning(
                "No text extracted from %s, page %s",
                path.name,
                page_no
            )
            continue

        for section_no, chunk in enumerate(chunks(text)):

            vector = get_embedder().encode(
                chunk,
                normalize_embeddings=True
            ).tolist()

            points.append(
                models.PointStruct(
                    id=str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"{digest}:{page_no}:{section_no}"
                        )
                    ),
                    vector=vector,
                    payload={
                        "text": chunk,
                        "source": path.name,
                        "page": page_no,
                        "section": section_no,
                        "document_id": digest
                    }
                )
            )

    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

    log.info(
        "Indexed %s chunks from %s",
        len(points),
        path.name
    )

    return len(points)


if __name__ == "__main__":

    folder = Path(
        sys.argv[1] if len(sys.argv) > 1 else "data/policies"
    )

    files = list(folder.glob("*.pdf"))

    if not files:
        print(f"No PDF files found in {folder.resolve()}")
        sys.exit(1)

    total = 0

    for file in files:
        try:
            total += ingest_file(file)

        except Exception:
            log.exception("Failed to ingest %s", file)

    print(f"Ingestion complete. New chunks indexed: {total}")
