"""Pydantic schemas for API requests, responses, citations, and ingestion."""

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


AnswerType = Literal[
    "retrieved_fact",
    "calculated",
    "not_found",
    "clarification_needed",
    "refused",
    "conflict_flagged",
]


class Citation(BaseModel):
    """Source citation pointing to a specific ingested document and page."""

    doc_id: str
    doc_name: str
    page: int
    authority_level: int
    effective_date: str
    snippet: str = ""


class ToolCallRecord(BaseModel):
    """Summary of a deterministic Python tool executed for a response."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    """Payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=1000)
    as_of_date: str | None = Field(
        default=None,
        description="Optional ISO date YYYY-MM-DD (defaults to today).",
    )


class AskResponse(BaseModel):
    """Structured response returned by POST /ask."""

    answer: str
    answer_type: AnswerType
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[ToolCallRecord] = Field(default_factory=list)
    superseded_notes: list[str] = Field(default_factory=list)
    as_of_date: str
    latency_ms: int = 0


class IngestResponse(BaseModel):
    """Response returned after ingesting a policy document."""

    doc_id: str
    doc_name: str
    pages_processed: int
    chunks_indexed: int
    status: str = "indexed"


class DocumentInfo(BaseModel):
    """Metadata summary for an ingested document."""

    doc_id: str
    doc_name: str
    authority_level: int
    effective_date: str
    supersedes: str = ""
    chunks: int = 0


class StudentSummary(BaseModel):
    """Student summary returned for the sidebar switcher and admin portal."""

    student_id: str
    full_name: str
    programme: str
    batch_year: int = 2024
    current_semester: int
    cgpa: float = 0.0
    active_backlogs: int = 0


class StudentCreate(BaseModel):
    """Admin payload to register a new student."""

    student_id: str = Field(..., pattern=r"^S\d{4}$", description="Format S followed by 4 digits, e.g. S1026")
    full_name: str = Field(..., min_length=2, max_length=100)
    programme: str = Field(..., min_length=2, max_length=50)
    batch_year: int = Field(..., ge=2000, le=2100)
    current_semester: int = Field(..., ge=1, le=10)
    cgpa: float = Field(..., ge=0.0, le=10.0)
    active_backlogs: int = Field(default=0, ge=0)


class StudentUpdate(BaseModel):
    """Admin payload to update an existing student's academic record."""

    full_name: str | None = Field(default=None, min_length=2, max_length=100)
    programme: str | None = Field(default=None, min_length=2, max_length=50)
    current_semester: int | None = Field(default=None, ge=1, le=10)
    cgpa: float | None = Field(default=None, ge=0.0, le=10.0)
    active_backlogs: int | None = Field(default=None, ge=0)


class AttendanceUpdate(BaseModel):
    """Admin payload to create or update a student's course attendance."""

    student_id: str = Field(..., pattern=r"^S\d{4}$")
    course_code: str = Field(..., min_length=2, max_length=20)
    classes_held: int = Field(..., gt=0)
    classes_attended: int = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_attended_le_held(self):
        if self.classes_attended > self.classes_held:
            raise ValueError("classes_attended cannot exceed classes_held.")
        return self
