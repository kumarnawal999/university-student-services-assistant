"""FastAPI server exposing query, live document ingestion, and metadata endpoints."""

from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import sqlite3
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from google.genai.errors import APIError
from pydantic import BaseModel

from app.agent import answer_question
from app.config import settings
from app.ingestion import get_chroma_collection, ingest_file, list_ingested_documents
from app.schemas import (
    AskRequest,
    AskResponse,
    AttendanceUpdate,
    DocumentInfo,
    IngestResponse,
    StudentCreate,
    StudentSummary,
    StudentUpdate,
)
from app.tools import (
    clear_chat_history,
    create_student,
    get_chat_history,
    list_courses,
    list_students,
    save_chat_message,
    update_student,
    upsert_attendance,
)
from scripts.seed_db import seed_database


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure SQLite database and docs directory exist on startup."""
    Path(settings.docs_dir).mkdir(parents=True, exist_ok=True)
    db_file = Path(settings.sqlite_db_path)
    if not db_file.exists():
        seed_database(db_file, reset=False)
    yield


app = FastAPI(
    title="University Student Services Assistant API",
    version="1.0.0",
    lifespan=lifespan,
)


class PolicyRuleUpdate(BaseModel):
    """Payload to add or update an active numeric policy rule in SQLite."""

    rule_name: str
    threshold: float
    effective_date: str
    source_doc: str
    description: str = ""


@app.get("/health")
def health_check() -> dict:
    """Report readiness of SQLite, ChromaDB, and Gemini API configuration."""
    db_exists = Path(settings.sqlite_db_path).exists()
    doc_chunks = get_chroma_collection().count()
    gemini_configured = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your_google_ai_studio_api_key_here"
    )
    return {
        "status": "ok",
        "sqlite_ready": db_exists,
        "indexed_chunks": doc_chunks,
        "gemini_model": settings.gemini_model,
        "gemini_configured": gemini_configured,
    }


def require_admin(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")) -> None:
    """Verify the X-Admin-Key header for privileged document and student-record routes."""
    expected = settings.admin_api_key.strip()
    if not expected:
        raise HTTPException(status_code=503, detail="ADMIN_API_KEY is not configured on the server.")
    if not x_admin_key or not secrets.compare_digest(x_admin_key.strip(), expected):
        raise HTTPException(status_code=403, detail="Admin privileges required. Invalid or missing X-Admin-Key.")


@app.get("/admin/verify", dependencies=[Depends(require_admin)])
def verify_admin() -> dict:
    """Confirm that the supplied X-Admin-Key is valid."""
    return {"status": "authorized", "role": "admin"}


@app.get("/students", response_model=list[StudentSummary])
def get_students() -> list[StudentSummary]:
    """List students for the Streamlit sidebar login switcher and admin portal."""
    return list_students()


@app.get("/courses")
def get_courses() -> list[dict]:
    """List courses stored in SQLite."""
    return list_courses()


@app.post("/admin/students", response_model=StudentSummary, dependencies=[Depends(require_admin)])
def admin_create_student(payload: StudentCreate) -> StudentSummary:
    """Create a new student record (admin only)."""
    try:
        return create_student(payload)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.patch("/admin/students/{student_id}", response_model=StudentSummary, dependencies=[Depends(require_admin)])
def admin_update_student(student_id: str, payload: StudentUpdate) -> StudentSummary:
    """Update a student's CGPA, active backlogs, semester, or programme (admin only)."""
    try:
        return update_student(student_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/admin/attendance", dependencies=[Depends(require_admin)])
def admin_upsert_attendance(payload: AttendanceUpdate) -> dict:
    """Update a student's course attendance (admin only)."""
    try:
        return upsert_attendance(payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/sources", response_model=list[DocumentInfo])
def get_sources() -> list[DocumentInfo]:
    """List all policy documents currently indexed in ChromaDB."""
    return list_ingested_documents()


@app.delete("/sources/{doc_id}", dependencies=[Depends(require_admin)])
def delete_source(doc_id: str) -> dict:
    """Remove all chunks for a document ID from ChromaDB (admin only)."""
    collection = get_chroma_collection()
    collection.delete(where={"doc_id": doc_id})
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/rules")
def get_rules() -> list[dict]:
    """List all policy thresholds stored in SQLite policy_rules."""
    with sqlite3.connect(settings.sqlite_db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT rule_name, threshold, effective_date, source_doc, description "
            "FROM policy_rules ORDER BY rule_name, effective_date DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/rules", dependencies=[Depends(require_admin)])
def upsert_rule(payload: PolicyRuleUpdate) -> dict:
    """Add or update a date-versioned numeric rule threshold in SQLite (admin only)."""
    with sqlite3.connect(settings.sqlite_db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO policy_rules VALUES (?, ?, ?, ?, ?)",
            (
                payload.rule_name.strip(),
                payload.threshold,
                payload.effective_date.strip(),
                payload.source_doc.strip(),
                payload.description.strip(),
            ),
        )
        conn.commit()
    return {"status": "saved", "rule_name": payload.rule_name}


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_admin)])
async def ingest_document(
    file: UploadFile = File(...),
    doc_id: str = Form(...),
    doc_name: str = Form(...),
    authority_level: int = Form(1),
    effective_date: str = Form(...),
    supersedes: str = Form(""),
) -> IngestResponse:
    """Upload a PDF/text policy document and index it into ChromaDB immediately."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")

    safe_name = Path(file.filename).name
    dest_dir = Path(settings.docs_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / safe_name

    content = await file.read()
    dest_path.write_bytes(content)

    try:
        return await run_in_threadpool(
            ingest_file,
            file_path=dest_path,
            doc_id=doc_id.strip(),
            doc_name=doc_name.strip(),
            authority_level=authority_level,
            effective_date=effective_date.strip(),
            supersedes=supersedes.strip(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_chat_owner(x_student_id: str | None, x_admin_key: str | None) -> str:
    """Resolve who owns the chat history from trusted session headers."""
    expected = settings.admin_api_key.strip()
    if expected and x_admin_key and secrets.compare_digest(x_admin_key.strip(), expected):
        return "ADMIN"
    cleaned = (x_student_id or "").strip().upper()
    if cleaned and cleaned not in {"GUEST", "NONE", "ADMIN"}:
        return cleaned
    return "GUEST"


@app.get("/chats")
def get_chats(
    x_student_id: str | None = Header(default=None, alias="X-Student-Id"),
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> list[dict]:
    """Return saved chat history for the currently logged-in student, admin, or guest."""
    owner_id = _resolve_chat_owner(x_student_id, x_admin_key)
    return get_chat_history(owner_id)


@app.delete("/chats")
def delete_chats(
    x_student_id: str | None = Header(default=None, alias="X-Student-Id"),
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> dict:
    """Clear saved chat history for the currently logged-in student, admin, or guest."""
    owner_id = _resolve_chat_owner(x_student_id, x_admin_key)
    deleted = clear_chat_history(owner_id)
    return {"status": "cleared", "owner_id": owner_id, "deleted": deleted}


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    x_student_id: str | None = Header(default=None, alias="X-Student-Id"),
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> AskResponse:
    """Answer a student's policy or personal academic question and persist the exchange."""
    try:
        response = answer_question(
            question=payload.question,
            student_id=x_student_id,
            as_of_date=payload.as_of_date,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc

    owner_id = _resolve_chat_owner(x_student_id, x_admin_key)
    save_chat_message(owner_id, "user", payload.question)
    save_chat_message(owner_id, "assistant", response.answer, meta=response.model_dump())
    return response
