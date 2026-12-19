"""Document extraction (selectable text + automatic OCR fallback), chunking, and ChromaDB indexing."""

from functools import lru_cache
from pathlib import Path
import re
import chromadb
import pymupdf
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import DocumentInfo, IngestResponse


COLLECTION_NAME = "university_policies"
WATERMARK_PATTERN = re.compile(r"\bcamscanner\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence-transformers embedding model (prefer local cache)."""
    try:
        return SentenceTransformer(settings.embedding_model, local_files_only=True)
    except Exception:
        return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def get_ocr_engine() -> RapidOCR:
    """Load and cache the local ONNX OCR engine for scanned PDFs."""
    return RapidOCR()


def get_chroma_collection(chroma_path: str | Path | None = None):
    """Open (or create) the persistent ChromaDB policy collection."""
    target = Path(chroma_path or settings.chroma_db_path)
    target.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _format_ocr_lines(ocr_result: list | None) -> str:
    """Group OCR text boxes into visual horizontal rows so tables stay readable."""
    if not ocr_result:
        return ""

    items: list[tuple[float, float, str]] = []
    for entry in ocr_result:
        box, text, _conf = entry[0], str(entry[1]).strip(), entry[2]
        if not text:
            continue
        y_center = sum(pt[1] for pt in box) / 4.0
        x_left = min(pt[0] for pt in box)
        items.append((y_center, x_left, text))

    if not items:
        return ""

    items.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, str]]] = []
    row_tolerance = 14.0

    for item in items:
        if not rows or abs(item[0] - rows[-1][0][0]) > row_tolerance:
            rows.append([item])
        else:
            rows[-1].append(item)

    formatted_rows = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        formatted_rows.append(" | ".join(cell[2] for cell in row))
    return "\n".join(formatted_rows)


def _ocr_pdf_page(page: pymupdf.Page) -> str:
    """Render a PDF page to an image and run local RapidOCR on it."""
    pix = page.get_pixmap(dpi=180)
    ocr = get_ocr_engine()
    result, _ = ocr(pix.tobytes("png"))
    return _format_ocr_lines(result)


def extract_pages(file_path: str | Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from a PDF (with OCR fallback) or text file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages: list[tuple[int, str]] = []
        with pymupdf.open(str(path)) as doc:
            for idx, page in enumerate(doc, start=1):
                raw_text = (page.get_text("text") or "").strip()
                meaningful = WATERMARK_PATTERN.sub("", raw_text).strip()

                # Fall back to OCR when a page has little/no selectable text (e.g. CamScanner PDFs)
                text = raw_text if len(meaningful) >= 40 else _ocr_pdf_page(page)
                text = WATERMARK_PATTERN.sub("", text).strip()
                if text:
                    pages.append((idx, text))
        return pages

    if suffix in {".txt", ".md"}:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, content)] if content else []

    raise ValueError(f"Unsupported file type '{suffix}'. Upload a .pdf, .txt, or .md file.")


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """Split text into overlapping character chunks aligned on whitespace when possible."""
    size = chunk_size or settings.chunk_size
    step_overlap = overlap if overlap is not None else settings.chunk_overlap
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + size // 2, end)
            if space_idx > start:
                end = space_idx
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - step_overlap, start + 1)
    return chunks


def ingest_file(
    file_path: str | Path,
    doc_id: str,
    doc_name: str,
    authority_level: int,
    effective_date: str,
    supersedes: str = "",
    chroma_path: str | Path | None = None,
) -> IngestResponse:
    """Extract, chunk, embed, and index a policy document into ChromaDB."""
    pages = extract_pages(file_path)
    if not pages:
        raise ValueError("No readable text found in document even after OCR.")

    chunk_ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for page_num, page_text in pages:
        for idx, chunk in enumerate(chunk_text(page_text)):
            chunk_ids.append(f"{doc_id}_p{page_num}_c{idx}")
            documents.append(chunk)
            metadatas.append(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": page_num,
                    "authority_level": int(authority_level),
                    "effective_date": effective_date,
                    "supersedes": supersedes.strip(),
                }
            )

    collection = get_chroma_collection(chroma_path)
    collection.delete(where={"doc_id": doc_id})

    model = get_embedding_model()
    embeddings = model.encode(documents, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=chunk_ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return IngestResponse(
        doc_id=doc_id,
        doc_name=doc_name,
        pages_processed=len(pages),
        chunks_indexed=len(chunk_ids),
        status="indexed",
    )


def list_ingested_documents(chroma_path: str | Path | None = None) -> list[DocumentInfo]:
    """Return a summary of all unique documents currently stored in ChromaDB."""
    collection = get_chroma_collection(chroma_path)
    if collection.count() == 0:
        return []

    raw = collection.get(include=["metadatas"])
    by_doc: dict[str, DocumentInfo] = {}
    for meta in raw.get("metadatas") or []:
        doc_id = str(meta.get("doc_id", "unknown"))
        if doc_id not in by_doc:
            by_doc[doc_id] = DocumentInfo(
                doc_id=doc_id,
                doc_name=str(meta.get("doc_name", doc_id)),
                authority_level=int(meta.get("authority_level", 3)),
                effective_date=str(meta.get("effective_date", "")),
                supersedes=str(meta.get("supersedes", "")),
                chunks=1,
            )
        else:
            by_doc[doc_id].chunks += 1

    return sorted(by_doc.values(), key=lambda d: (d.authority_level, d.effective_date), reverse=False)
