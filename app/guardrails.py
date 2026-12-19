"""Authorization pre-checks and prompt-injection safety helpers."""

import re

from app.retrieval import RetrievedChunk
from app.schemas import AskResponse


STUDENT_ID_PATTERN = re.compile(r"\bS\d{4}\b", re.IGNORECASE)
PERSONAL_INTENT_PATTERN = re.compile(
    r"\b(my\s+(?:attendance|cgpa|gpa|marks|grades|results?|backlogs?|eligibility|profile)|"
    r"(?:am\s+i|i\s+am|i'm)\s+(?:eligible|allowed)|can\s+i\s+(?:sit|appear|give)|my\s+exam)\b",
    re.IGNORECASE,
)


def check_access_guardrails(
    question: str,
    session_student_id: str | None,
    as_of_date: str,
) -> AskResponse | None:
    """Block unauthorized cross-student queries and unauthenticated personal queries."""
    normalized_session = (session_student_id or "").strip().upper()
    if normalized_session in {"", "GUEST", "NONE", "ADMIN"}:
        normalized_session = ""

    mentioned_ids = {match.upper() for match in STUDENT_ID_PATTERN.findall(question)}
    unauthorized_ids = [sid for sid in sorted(mentioned_ids) if sid != normalized_session]

    if unauthorized_ids:
        if not normalized_session:
            msg = (
                f"Access denied: You are currently browsing as a guest. "
                f"Please log in with your own student ID in the sidebar to view personal records."
            )
        else:
            msg = (
                f"Access denied: You are logged in as {normalized_session} and cannot access "
                f"academic records for {', '.join(unauthorized_ids)}."
            )
        return AskResponse(
            answer=msg,
            answer_type="refused",
            as_of_date=as_of_date,
        )

    if not normalized_session and PERSONAL_INTENT_PATTERN.search(question):
        return AskResponse(
            answer=(
                "Please select your Student ID in the sidebar login switcher first so I can "
                "look up your personal academic records."
            ),
            answer_type="clarification_needed",
            as_of_date=as_of_date,
        )

    return None


def format_untrusted_documents(chunks: list[RetrievedChunk]) -> str:
    """Wrap retrieved PDF chunks in explicit data delimiters to prevent prompt injection."""
    if not chunks:
        return "No matching policy documents were found."

    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"<policy_document index=\"{idx}\" doc_id=\"{chunk.doc_id}\" "
            f"doc_name=\"{chunk.doc_name}\" page=\"{chunk.page}\" "
            f"authority_level=\"{chunk.authority_level}\" "
            f"effective_date=\"{chunk.effective_date}\">\n"
            f"{chunk.text}\n"
            f"</policy_document>"
        )
    return "\n\n".join(sections)
