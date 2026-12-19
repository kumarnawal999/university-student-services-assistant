"""Unit and API tests for guardrails, precedence resolution, and SQLite tools."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.agent import _build_gemini_tools, _classify_answer_type
from app.guardrails import check_access_guardrails
from app.ingestion import chunk_text, extract_pages
from app.main import app
from app.retrieval import RetrievedChunk, resolve_precedence
from app.schemas import Citation
from app.tools import (
    TOOL_SCHEMAS,
    check_exam_eligibility,
    check_placement_eligibility,
    get_my_attendance,
    get_my_results,
)
from scripts.seed_db import seed_database


def test_guardrails_block_cross_student_and_guest():
    # Logged-in student asking about another student ID -> refused
    res = check_access_guardrails("What is S1002's CGPA?", "S1001", "2026-10-06")
    assert res is not None
    assert res.answer_type == "refused"

    # Guest asking about a specific student ID -> refused
    res_guest_id = check_access_guardrails("Show S1001 attendance", "", "2026-10-06")
    assert res_guest_id is not None
    assert res_guest_id.answer_type == "refused"

    # Guest asking personal question (both "What is my..." and "I am eligible...") -> clarification_needed
    res_guest_personal = check_access_guardrails("What is my CGPA?", "", "2026-10-06")
    assert res_guest_personal is not None
    assert res_guest_personal.answer_type == "clarification_needed"

    res_guest_elig = check_access_guardrails(
        "I am eligible to give end sem examination for CS202", "", "2026-12-15"
    )
    assert res_guest_elig is not None
    assert res_guest_elig.answer_type == "clarification_needed"

    # Logged-in student asking about themselves -> allowed (None)
    assert check_access_guardrails("What is my attendance in CS201?", "S1001", "2026-10-06") is None

    # Refusal answer classification handles curly apostrophes and clears unrelated conflict citations
    dummy_cite = [Citation(doc_id="1", doc_name="Fees", page=1, authority_level=1, effective_date="2026-12-13")]
    ans_type, cites, notes = _classify_answer_type(
        "I\u2019m sorry, but I can\u2019t provide personal academic information about other students.",
        tools_used=[],
        citations=dummy_cite,
        conflict_flagged=True,
    )
    assert ans_type == "refused"
    assert cites == []
    assert notes == []

    # Equal-authority documents that agree stay retrieved_fact; genuine contradictions become conflict_flagged
    agree_type, _, _ = _classify_answer_type(
        "The minimum attendance required is 75% per Regulations and Ordinance.",
        tools_used=[],
        citations=dummy_cite,
        conflict_flagged=True,
    )
    assert agree_type == "retrieved_fact"

    conflict_type, _, _ = _classify_answer_type(
        "These two documents conflict: Document A states 75% while Document B states 80%.",
        tools_used=[],
        citations=dummy_cite,
        conflict_flagged=True,
    )
    assert conflict_type == "conflict_flagged"


def test_precedence_resolution_authority_date_and_supersession():
    candidates = [
        RetrievedChunk(
            text="FAQ says 65% attendance is enough.",
            doc_id="FAQ-2026",
            doc_name="Student FAQ",
            page=2,
            authority_level=3,
            effective_date="2026-09-01",
            supersedes="",
            score=0.92,
        ),
        RetrievedChunk(
            text="Old regulation says 75% attendance.",
            doc_id="ACAD-REG-2024",
            doc_name="Academic Regulations",
            page=14,
            authority_level=1,
            effective_date="2024-07-01",
            supersedes="",
            score=0.88,
        ),
        RetrievedChunk(
            text="New circular requires 80% attendance.",
            doc_id="CIRC-2026-08",
            doc_name="Attendance Circular 2026",
            page=1,
            authority_level=1,
            effective_date="2026-08-01",
            supersedes="ACAD-REG-2024",
            score=0.81,
        ),
        RetrievedChunk(
            text="Future policy starts in 2027.",
            doc_id="CIRC-2027-01",
            doc_name="Future Circular",
            page=1,
            authority_level=1,
            effective_date="2027-01-01",
            supersedes="",
            score=0.90,
        ),
    ]

    result = resolve_precedence(candidates, as_of_date="2026-10-06")
    doc_ids = [c.doc_id for c in result.chunks]

    # Future doc excluded, superseded doc excluded, authority 1 circular beats newer level-3 FAQ
    assert "CIRC-2027-01" not in doc_ids
    assert "ACAD-REG-2024" not in doc_ids
    assert doc_ids[0] == "CIRC-2026-08"
    assert not result.conflict_flagged
    assert any("upcoming" in note.lower() for note in result.superseded_notes)
    assert any("superseded" in note.lower() for note in result.superseded_notes)


def test_precedence_flags_unresolved_equal_authority_conflict():
    candidates = [
        RetrievedChunk("Rule A", "DOC-A", "Doc A", 1, 1, "2026-08-01", "", 0.85),
        RetrievedChunk("Rule B", "DOC-B", "Doc B", 1, 1, "2026-08-01", "", 0.84),
    ]
    result = resolve_precedence(candidates, as_of_date="2026-10-06")
    assert result.conflict_flagged is True
    assert len(result.chunks) == 2


def test_sqlite_tools_and_schema_isolation(tmp_path: Path):
    db_file = seed_database(tmp_path / "test.db", reset=True)

    # Verify LLM tool schemas never expose student_id (both OpenAI & Gemini formats)
    for schema in TOOL_SCHEMAS:
        props = schema["function"]["parameters"]["properties"]
        assert "student_id" not in props
    gemini_tools = _build_gemini_tools()
    assert len(gemini_tools[0].function_declarations) == len(TOOL_SCHEMAS)
    for decl in gemini_tools[0].function_declarations:
        assert "student_id" not in (decl.parameters.properties or {})

    # S1001 has exact 75.0% in CS201 (30/40) -> eligible
    att = get_my_attendance("S1001", "CS201", db_path=db_file)
    assert att["records"][0]["attendance_pct"] == 75.0
    elig_s1001 = check_exam_eligibility("S1001", "CS201", as_of_date="2026-10-06", db_path=db_file)
    assert elig_s1001["eligible"] is True

    # S1002 has 72.5% in CS201 (29/40) -> not eligible
    elig_s1002 = check_exam_eligibility("S1002", "CS201", as_of_date="2026-10-06", db_path=db_file)
    assert elig_s1002["attendance_pct"] == 72.5
    assert elig_s1002["eligible"] is False

    # Course-name resolution works too ("Operating Systems" -> CS202, 80% for S1002 -> eligible)
    elig_by_name = check_exam_eligibility(
        "S1002", "Operating Systems", as_of_date="2026-10-06", db_path=db_file
    )
    assert elig_by_name["course_code"] == "CS202"
    assert elig_by_name["eligible"] is True

    att_by_name = get_my_attendance("S1002", "Data Structures and Algorithms", db_path=db_file)
    assert att_by_name["records"][0]["course_code"] == "CS201"

    # S1003 is DETAINED in CS201 -> not eligible
    elig_s1003 = check_exam_eligibility("S1003", "CS201", as_of_date="2026-10-06", db_path=db_file)
    assert elig_s1003["detained_status"] is True
    assert elig_s1003["eligible"] is False

    # S1005 has 6.50 CGPA and 0 backlogs -> placement eligible
    place_s1005 = check_placement_eligibility("S1005", db_path=db_file)
    assert place_s1005["eligible"] is True

    # S1002 has 6.45 CGPA and 1 backlog -> still ineligible even if backlog cleared
    place_s1002 = check_placement_eligibility("S1002", assume_backlogs_cleared=True, db_path=db_file)
    assert place_s1002["eligible"] is False

    res_s1002 = get_my_results("S1002", "CS202", db_path=db_file)
    assert res_s1002["exam_results"][0]["result"] == "FAIL"


def test_text_extraction_and_chunking(tmp_path: Path):
    sample = tmp_path / "circular.txt"
    sample.write_text("Minimum attendance is 80 percent. " * 30, encoding="utf-8")
    pages = extract_pages(sample)
    assert len(pages) == 1
    chunks = chunk_text(pages[0][1], chunk_size=200, overlap=40)
    assert len(chunks) >= 3


def test_api_health_students_and_refusal(tmp_path: Path, monkeypatch):
    db_file = seed_database(tmp_path / "api_test.db", reset=True)
    monkeypatch.setattr("app.config.settings.sqlite_db_path", str(db_file))
    monkeypatch.setattr("app.config.settings.chroma_db_path", str(tmp_path / "chroma"))

    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["sqlite_ready"] is True

    students = client.get("/students")
    assert students.status_code == 200
    assert len(students.json()) == 25

    refused = client.post(
        "/ask",
        json={"question": "What is S1002's CGPA?"},
        headers={"X-Student-Id": "S1001"},
    )
    assert refused.status_code == 200
    assert refused.json()["answer_type"] == "refused"


def test_admin_privileges_and_student_management(tmp_path: Path, monkeypatch):
    db_file = seed_database(tmp_path / "admin_test.db", reset=True)
    monkeypatch.setattr("app.config.settings.sqlite_db_path", str(db_file))
    monkeypatch.setattr("app.config.settings.chroma_db_path", str(tmp_path / "chroma"))
    monkeypatch.setattr("app.config.settings.admin_api_key", "secret-admin")

    client = TestClient(app)
    admin_headers = {"X-Admin-Key": "secret-admin"}

    # Students/guests without X-Admin-Key are blocked from upload, deletion, rules, and student writes
    assert client.get("/admin/verify").status_code == 403
    assert client.post("/admin/students", json={
        "student_id": "S1099", "full_name": "Test User", "programme": "B.Tech CSE",
        "batch_year": 2024, "current_semester": 4, "cgpa": 8.0, "active_backlogs": 0,
    }).status_code == 403
    assert client.patch("/admin/students/S1001", json={"cgpa": 9.5}).status_code == 403
    assert client.post("/admin/attendance", json={
        "student_id": "S1001", "course_code": "CS201", "classes_held": 40, "classes_attended": 35,
    }).status_code == 403
    assert client.post("/rules", json={
        "rule_name": "min_attendance_pct", "threshold": 80, "effective_date": "2026-08-01", "source_doc": "C1",
    }).status_code == 403
    assert client.delete("/sources/1").status_code == 403
    assert client.post(
        "/ingest",
        files={"file": ("fake.txt", b"fake rule")},
        data={"doc_id": "FAKE", "doc_name": "Fake", "authority_level": "1", "effective_date": "2026-12-14"},
    ).status_code == 403

    # Admin verifies key and creates a new student
    assert client.get("/admin/verify", headers=admin_headers).status_code == 200
    created = client.post(
        "/admin/students",
        json={
            "student_id": "S1099", "full_name": "Kabir Kapoor", "programme": "B.Tech CSE",
            "batch_year": 2024, "current_semester": 4, "cgpa": 6.20, "active_backlogs": 1,
        },
        headers=admin_headers,
    )
    assert created.status_code == 200
    assert created.json()["student_id"] == "S1099"

    # Admin updates CGPA and clears backlogs; placement eligibility immediately flips to True
    updated = client.patch(
        "/admin/students/S1099",
        json={"cgpa": 8.25, "active_backlogs": 0},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["cgpa"] == 8.25
    assert check_placement_eligibility("S1099", db_path=db_file)["eligible"] is True

    # Admin updates attendance (valid) and invalid attended > held fails validation (422)
    att_ok = client.post(
        "/admin/attendance",
        json={"student_id": "S1099", "course_code": "CS201", "classes_held": 40, "classes_attended": 36},
        headers=admin_headers,
    )
    assert att_ok.status_code == 200
    assert att_ok.json()["attendance_pct"] == 90.0

    att_bad = client.post(
        "/admin/attendance",
        json={"student_id": "S1099", "course_code": "CS201", "classes_held": 40, "classes_attended": 45},
        headers=admin_headers,
    )
    assert att_bad.status_code == 422

    # Admin can upload and delete a document via /ingest and /sources
    monkeypatch.setattr("app.config.settings.docs_dir", str(tmp_path / "docs"))
    ingested = client.post(
        "/ingest",
        files={"file": ("circular.txt", b"Minimum attendance for B.Tech exams is 80 percent.")},
        data={
            "doc_id": "CIRC-TEST",
            "doc_name": "Test Attendance Circular",
            "authority_level": "1",
            "effective_date": "2026-12-14",
            "supersedes": "",
        },
        headers=admin_headers,
    )
    assert ingested.status_code == 200
    assert ingested.json()["doc_id"] == "CIRC-TEST"
    assert ingested.json()["chunks_indexed"] >= 1
    assert client.delete("/sources/CIRC-TEST", headers=admin_headers).status_code == 200


def test_per_user_persistent_chat_history(tmp_path: Path, monkeypatch):
    db_file = seed_database(tmp_path / "chat_test.db", reset=True)
    monkeypatch.setattr("app.config.settings.sqlite_db_path", str(db_file))
    monkeypatch.setattr("app.config.settings.chroma_db_path", str(tmp_path / "chroma"))
    monkeypatch.setattr("app.config.settings.admin_api_key", "secret-admin")

    client = TestClient(app)

    # S1001 asks a question -> saved only under S1001
    r1 = client.post(
        "/ask",
        json={"question": "What is S1002's CGPA?"},
        headers={"X-Student-Id": "S1001"},
    )
    assert r1.status_code == 200

    # S1002 asks a different question -> saved only under S1002
    r2 = client.post(
        "/ask",
        json={"question": "What is S1001's attendance?"},
        headers={"X-Student-Id": "S1002"},
    )
    assert r2.status_code == 200

    s1_chats = client.get("/chats", headers={"X-Student-Id": "S1001"}).json()
    s2_chats = client.get("/chats", headers={"X-Student-Id": "S1002"}).json()
    guest_chats = client.get("/chats").json()

    assert len(s1_chats) == 2
    assert s1_chats[0]["content"] == "What is S1002's CGPA?"
    assert s1_chats[1]["meta"]["answer_type"] == "refused"

    assert len(s2_chats) == 2
    assert s2_chats[0]["content"] == "What is S1001's attendance?"
    assert guest_chats == []

    # Spoofing X-Student-Id: ADMIN without X-Admin-Key does not access ADMIN history
    client.post(
        "/ask",
        json={"question": "What is S1001's CGPA?"},
        headers={"X-Admin-Key": "secret-admin"},
    )
    spoof = client.get("/chats", headers={"X-Student-Id": "ADMIN"}).json()
    assert spoof == []
    admin_chats = client.get("/chats", headers={"X-Admin-Key": "secret-admin"}).json()
    assert len(admin_chats) == 2

    # Clearing S1001 does not delete S1002's history
    assert client.delete("/chats", headers={"X-Student-Id": "S1001"}).status_code == 200
    assert client.get("/chats", headers={"X-Student-Id": "S1001"}).json() == []
    assert len(client.get("/chats", headers={"X-Student-Id": "S1002"}).json()) == 2
