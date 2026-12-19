"""Deterministic SQLite lookup and eligibility calculation tools."""

from datetime import date, datetime, timezone
import json
import sqlite3
from pathlib import Path
from typing import Any

from app.config import settings
from app.schemas import AttendanceUpdate, StudentCreate, StudentSummary, StudentUpdate


# Tool schemas exposed to the LLM.
# Notice `student_id` is intentionally omitted: the backend injects the trusted session ID.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_my_attendance",
            "description": (
                "Get the logged-in student's attendance records (classes held, attended, and "
                "percentage). Optionally filter by a single course_code such as CS201."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "course_code": {
                        "type": ["string", "null"],
                        "description": "Optional course code or course name (e.g. CS201 or Operating Systems). Pass null or omit to list all courses.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_my_results",
            "description": (
                "Get the logged-in student's CGPA, active backlogs, and course exam results "
                "(marks and PASS/FAIL/ABSENT/DETAINED status)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "course_code": {
                        "type": ["string", "null"],
                        "description": "Optional course code or course name (e.g. CS202 or Operating Systems). Pass null or omit to list all results.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_exam_eligibility",
            "description": (
                "Deterministically check whether the logged-in student is eligible to sit for "
                "the end-semester exam in a given course_code against the active attendance rule."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "course_code": {
                        "type": "string",
                        "description": "Course code or course name to check (e.g. CS201 or Operating Systems).",
                    }
                },
                "required": ["course_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_placement_eligibility",
            "description": (
                "Deterministically check whether the logged-in student is eligible for campus "
                "placements based on CGPA and active backlogs. Supports what-if simulation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "assume_backlogs_cleared": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Set true for what-if questions like 'If I pass my supplementary exam, "
                            "will I be eligible for placements?'."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
]


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    target = str(db_path or settings.sqlite_db_path)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    return conn


def get_active_rule(
    conn: sqlite3.Connection,
    rule_name: str,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Fetch the latest active threshold for a rule from policy_rules."""
    target_date = as_of_date or date.today().isoformat()
    row = conn.execute(
        """
        SELECT rule_name, threshold, effective_date, source_doc, description
        FROM policy_rules
        WHERE rule_name = ? AND effective_date <= ?
        ORDER BY effective_date DESC
        LIMIT 1
        """,
        (rule_name, target_date),
    ).fetchone()
    if not row:
        raise ValueError(f"Active policy rule '{rule_name}' not found for date {target_date}.")
    return dict(row)


def list_students(db_path: str | Path | None = None) -> list[StudentSummary]:
    """Return available students for the sidebar login switcher and admin portal."""
    target = Path(db_path or settings.sqlite_db_path)
    if not target.exists():
        return []
    with _connect(target) as conn:
        rows = conn.execute(
            "SELECT student_id, full_name, programme, batch_year, current_semester, cgpa, active_backlogs "
            "FROM students ORDER BY student_id"
        ).fetchall()
    return [StudentSummary(**dict(r)) for r in rows]


def list_courses(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all courses stored in SQLite."""
    target = Path(db_path or settings.sqlite_db_path)
    if not target.exists():
        return []
    with _connect(target) as conn:
        rows = conn.execute(
            "SELECT course_code, course_name, programme, semester, credits FROM courses ORDER BY course_code"
        ).fetchall()
    return [dict(r) for r in rows]


def create_student(payload: StudentCreate, db_path: str | Path | None = None) -> StudentSummary:
    """Insert a new student into SQLite, raising ValueError if student_id already exists."""
    sid = payload.student_id.strip().upper()
    with _connect(db_path) as conn:
        existing = conn.execute("SELECT 1 FROM students WHERE student_id = ?", (sid,)).fetchone()
        if existing:
            raise ValueError(f"Student '{sid}' already exists.")
        conn.execute(
            "INSERT INTO students (student_id, full_name, programme, batch_year, current_semester, cgpa, active_backlogs) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                sid,
                payload.full_name.strip(),
                payload.programme.strip(),
                payload.batch_year,
                payload.current_semester,
                round(payload.cgpa, 2),
                payload.active_backlogs,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT student_id, full_name, programme, batch_year, current_semester, cgpa, active_backlogs "
            "FROM students WHERE student_id = ?",
            (sid,),
        ).fetchone()
    return StudentSummary(**dict(row))


def update_student(
    student_id: str,
    payload: StudentUpdate,
    db_path: str | Path | None = None,
) -> StudentSummary:
    """Update editable fields on an existing student record."""
    sid = student_id.strip().upper()
    updates = payload.model_dump(exclude_none=True)
    if not updates:
        raise ValueError("No fields provided to update.")

    if "cgpa" in updates:
        updates["cgpa"] = round(float(updates["cgpa"]), 2)
    if "full_name" in updates:
        updates["full_name"] = updates["full_name"].strip()
    if "programme" in updates:
        updates["programme"] = updates["programme"].strip()

    set_clause = ", ".join(f"{col} = ?" for col in updates)
    params = list(updates.values()) + [sid]

    with _connect(db_path) as conn:
        existing = conn.execute("SELECT 1 FROM students WHERE student_id = ?", (sid,)).fetchone()
        if not existing:
            raise KeyError(f"Student '{sid}' not found.")
        conn.execute(f"UPDATE students SET {set_clause} WHERE student_id = ?", params)
        conn.commit()
        row = conn.execute(
            "SELECT student_id, full_name, programme, batch_year, current_semester, cgpa, active_backlogs "
            "FROM students WHERE student_id = ?",
            (sid,),
        ).fetchone()
    return StudentSummary(**dict(row))


def upsert_attendance(payload: AttendanceUpdate, db_path: str | Path | None = None) -> dict[str, Any]:
    """Create or update a student's attendance record for a course."""
    sid = payload.student_id.strip().upper()
    code = payload.course_code.strip().upper()
    with _connect(db_path) as conn:
        if not conn.execute("SELECT 1 FROM students WHERE student_id = ?", (sid,)).fetchone():
            raise KeyError(f"Student '{sid}' not found.")
        if not conn.execute("SELECT 1 FROM courses WHERE UPPER(course_code) = ?", (code,)).fetchone():
            raise KeyError(f"Course '{code}' not found.")
        conn.execute(
            "INSERT OR REPLACE INTO attendance (student_id, course_code, classes_held, classes_attended) "
            "VALUES (?, ?, ?, ?)",
            (sid, code, payload.classes_held, payload.classes_attended),
        )
        conn.commit()
    pct = round((payload.classes_attended / payload.classes_held) * 100, 2)
    return {
        "student_id": sid,
        "course_code": code,
        "classes_held": payload.classes_held,
        "classes_attended": payload.classes_attended,
        "attendance_pct": pct,
    }


def _resolve_course_code(conn: sqlite3.Connection, course_query: str) -> str | None:
    """Resolve a course code or course name (e.g. 'Operating Systems') to canonical course_code."""
    cleaned = course_query.strip().upper()
    if not cleaned:
        return None
    row = conn.execute(
        "SELECT course_code FROM courses WHERE UPPER(course_code) = ? OR UPPER(course_name) = ? LIMIT 1",
        (cleaned, cleaned),
    ).fetchone()
    if row:
        return str(row["course_code"])
    partial = conn.execute(
        "SELECT course_code FROM courses WHERE UPPER(course_name) LIKE ? ORDER BY LENGTH(course_name) ASC LIMIT 1",
        (f"%{cleaned}%",),
    ).fetchone()
    return str(partial["course_code"]) if partial else None


def get_my_attendance(
    student_id: str,
    course_code: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute exact attendance percentage from SQLite for the authenticated student."""
    with _connect(db_path) as conn:
        if course_code and course_code.strip():
            resolved = _resolve_course_code(conn, course_code) or course_code.strip().upper()
            rows = conn.execute(
                """
                SELECT a.course_code, c.course_name, a.classes_held, a.classes_attended
                FROM attendance a
                JOIN courses c ON a.course_code = c.course_code
                WHERE a.student_id = ? AND UPPER(a.course_code) = UPPER(?)
                """,
                (student_id, resolved),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.course_code, c.course_name, a.classes_held, a.classes_attended
                FROM attendance a
                JOIN courses c ON a.course_code = c.course_code
                WHERE a.student_id = ?
                ORDER BY a.course_code
                """,
                (student_id,),
            ).fetchall()

    if not rows:
        return {"student_id": student_id, "records": [], "note": "No matching attendance records found."}

    records = []
    for row in rows:
        held = int(row["classes_held"])
        attended = int(row["classes_attended"])
        pct = round((attended / held) * 100, 2) if held > 0 else 0.0
        records.append(
            {
                "course_code": row["course_code"],
                "course_name": row["course_name"],
                "classes_held": held,
                "classes_attended": attended,
                "attendance_pct": pct,
            }
        )
    return {"student_id": student_id, "records": records}


def get_my_results(
    student_id: str,
    course_code: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve CGPA, active backlogs, and exam results for the authenticated student."""
    with _connect(db_path) as conn:
        student = conn.execute(
            "SELECT student_id, full_name, programme, current_semester, cgpa, active_backlogs "
            "FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if not student:
            return {"error": f"Student {student_id} not found."}

        if course_code and course_code.strip():
            resolved = _resolve_course_code(conn, course_code) or course_code.strip().upper()
            rows = conn.execute(
                """
                SELECT r.course_code, c.course_name, r.exam_session, r.exam_type,
                       r.total_marks, r.max_marks, r.result
                FROM results r
                JOIN courses c ON r.course_code = c.course_code
                WHERE r.student_id = ? AND UPPER(r.course_code) = UPPER(?)
                ORDER BY r.exam_session DESC
                """,
                (student_id, resolved),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.course_code, c.course_name, r.exam_session, r.exam_type,
                       r.total_marks, r.max_marks, r.result
                FROM results r
                JOIN courses c ON r.course_code = c.course_code
                WHERE r.student_id = ?
                ORDER BY r.course_code
                """,
                (student_id,),
            ).fetchall()

    return {
        **dict(student),
        "exam_results": [dict(r) for r in rows],
    }


def check_exam_eligibility(
    student_id: str,
    course_code: str,
    as_of_date: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically verify exam eligibility using attendance and policy_rules."""
    with _connect(db_path) as conn:
        code = _resolve_course_code(conn, course_code) or course_code.strip().upper()
        rule = get_active_rule(conn, "min_attendance_pct", as_of_date)
        att_row = conn.execute(
            """
            SELECT a.classes_held, a.classes_attended, c.course_name
            FROM attendance a
            JOIN courses c ON a.course_code = c.course_code
            WHERE a.student_id = ? AND UPPER(a.course_code) = ?
            """,
            (student_id, code),
        ).fetchone()
        res_row = conn.execute(
            """
            SELECT result FROM results
            WHERE student_id = ? AND UPPER(course_code) = ?
            ORDER BY exam_session DESC LIMIT 1
            """,
            (student_id, code),
        ).fetchone()
        enrolled = [
            r["course_code"]
            for r in conn.execute(
                "SELECT course_code FROM attendance WHERE student_id = ? ORDER BY course_code",
                (student_id,),
            ).fetchall()
        ]

    if not att_row:
        return {
            "student_id": student_id,
            "course_code": code,
            "enrolled_courses": enrolled,
            "error": "Course attendance record not found for that course.",
        }

    held = int(att_row["classes_held"])
    attended = int(att_row["classes_attended"])
    pct = round((attended / held) * 100, 2) if held > 0 else 0.0
    required = float(rule["threshold"])
    is_detained = bool(res_row and res_row["result"] == "DETAINED")
    eligible = (pct >= required) and not is_detained

    return {
        "student_id": student_id,
        "course_code": code,
        "course_name": att_row["course_name"],
        "classes_held": held,
        "classes_attended": attended,
        "attendance_pct": pct,
        "required_min_pct": required,
        "detained_status": is_detained,
        "eligible": eligible,
        "rule_applied": {
            "rule_name": rule["rule_name"],
            "source_doc": rule["source_doc"],
            "effective_date": rule["effective_date"],
        },
    }


def check_placement_eligibility(
    student_id: str,
    assume_backlogs_cleared: bool = False,
    as_of_date: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically check campus placement eligibility (supports backlog what-if)."""
    with _connect(db_path) as conn:
        student = conn.execute(
            "SELECT student_id, full_name, programme, cgpa, active_backlogs FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if not student:
            return {"error": f"Student {student_id} not found."}

        cgpa_rule = get_active_rule(conn, "min_placement_cgpa", as_of_date)
        backlog_rule = get_active_rule(conn, "max_placement_backlogs", as_of_date)

    cgpa = float(student["cgpa"])
    actual_backlogs = int(student["active_backlogs"])
    effective_backlogs = 0 if assume_backlogs_cleared else actual_backlogs

    min_cgpa = float(cgpa_rule["threshold"])
    max_backlogs = int(backlog_rule["threshold"])
    eligible = (cgpa >= min_cgpa) and (effective_backlogs <= max_backlogs)

    return {
        "student_id": student_id,
        "full_name": student["full_name"],
        "cgpa": cgpa,
        "required_min_cgpa": min_cgpa,
        "actual_active_backlogs": actual_backlogs,
        "evaluated_backlogs": effective_backlogs,
        "assumed_backlogs_cleared": assume_backlogs_cleared,
        "max_allowed_backlogs": max_backlogs,
        "eligible": eligible,
        "rules_applied": [
            {"rule_name": cgpa_rule["rule_name"], "source_doc": cgpa_rule["source_doc"]},
            {"rule_name": backlog_rule["rule_name"], "source_doc": backlog_rule["source_doc"]},
        ],
    }


def execute_tool_for_student(
    tool_name: str,
    arguments: dict[str, Any],
    student_id: str,
    as_of_date: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Dispatch an LLM tool call safely with the session's authenticated student_id."""
    if not student_id:
        return {"error": "Student is not logged in. Ask the user to select a Student ID in the sidebar."}

    if tool_name == "get_my_attendance":
        return get_my_attendance(
            student_id=student_id,
            course_code=arguments.get("course_code"),
            db_path=db_path,
        )
    if tool_name == "get_my_results":
        return get_my_results(
            student_id=student_id,
            course_code=arguments.get("course_code"),
            db_path=db_path,
        )
    if tool_name == "check_exam_eligibility":
        course_code = arguments.get("course_code")
        if not course_code:
            return {"error": "Missing required argument: course_code."}
        return check_exam_eligibility(
            student_id=student_id,
            course_code=course_code,
            as_of_date=as_of_date,
            db_path=db_path,
        )
    if tool_name == "check_placement_eligibility":
        return check_placement_eligibility(
            student_id=student_id,
            assume_backlogs_cleared=bool(arguments.get("assume_backlogs_cleared", False)),
            as_of_date=as_of_date,
            db_path=db_path,
        )

    return {"error": f"Unknown tool: {tool_name}"}


def _ensure_chat_table(conn: sqlite3.Connection) -> None:
    """Create chat_history table if upgrading an existing database."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            meta_json TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )


def save_chat_message(
    owner_id: str,
    role: str,
    content: str,
    meta: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Persist a single user or assistant chat message scoped to owner_id."""
    meta_str = json.dumps(meta) if meta else ""
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        _ensure_chat_table(conn)
        conn.execute(
            "INSERT INTO chat_history (owner_id, role, content, meta_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (owner_id, role, content, meta_str, now),
        )
        conn.commit()


def get_chat_history(owner_id: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return ordered chat messages for the given owner_id."""
    target = Path(db_path or settings.sqlite_db_path)
    if not target.exists():
        return []
    with _connect(target) as conn:
        _ensure_chat_table(conn)
        rows = conn.execute(
            "SELECT role, content, meta_json, created_at FROM chat_history "
            "WHERE owner_id = ? ORDER BY id ASC",
            (owner_id,),
        ).fetchall()

    messages: list[dict[str, Any]] = []
    for row in rows:
        meta = json.loads(row["meta_json"]) if row["meta_json"] else None
        messages.append(
            {
                "role": row["role"],
                "content": row["content"],
                "meta": meta,
                "created_at": row["created_at"],
            }
        )
    return messages


def clear_chat_history(owner_id: str, db_path: str | Path | None = None) -> int:
    """Delete all saved chat messages for the given owner_id."""
    target = Path(db_path or settings.sqlite_db_path)
    if not target.exists():
        return 0
    with _connect(target) as conn:
        _ensure_chat_table(conn)
        cur = conn.execute("DELETE FROM chat_history WHERE owner_id = ?", (owner_id,))
        conn.commit()
        return cur.rowcount
