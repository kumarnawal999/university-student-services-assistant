"""Initialize and populate the synthetic SQLite university database."""

import random
import sqlite3
from pathlib import Path

from app.config import settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    programme TEXT NOT NULL,
    batch_year INTEGER NOT NULL,
    current_semester INTEGER NOT NULL,
    cgpa REAL NOT NULL,
    active_backlogs INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS courses (
    course_code TEXT PRIMARY KEY,
    course_name TEXT NOT NULL,
    programme TEXT NOT NULL,
    semester INTEGER NOT NULL,
    credits INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance (
    student_id TEXT NOT NULL,
    course_code TEXT NOT NULL,
    classes_held INTEGER NOT NULL,
    classes_attended INTEGER NOT NULL,
    PRIMARY KEY (student_id, course_code),
    FOREIGN KEY (student_id) REFERENCES students(student_id),
    FOREIGN KEY (course_code) REFERENCES courses(course_code)
);

CREATE TABLE IF NOT EXISTS results (
    student_id TEXT NOT NULL,
    course_code TEXT NOT NULL,
    exam_session TEXT NOT NULL,
    exam_type TEXT NOT NULL,
    total_marks INTEGER NOT NULL,
    max_marks INTEGER NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (student_id, course_code, exam_session),
    FOREIGN KEY (student_id) REFERENCES students(student_id),
    FOREIGN KEY (course_code) REFERENCES courses(course_code)
);

CREATE TABLE IF NOT EXISTS policy_rules (
    rule_name TEXT NOT NULL,
    threshold REAL NOT NULL,
    effective_date TEXT NOT NULL,
    source_doc TEXT NOT NULL,
    description TEXT NOT NULL,
    PRIMARY KEY (rule_name, effective_date)
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta_json TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
"""

COURSES = [
    ("CS201", "Data Structures and Algorithms", "B.Tech CSE", 4, 4),
    ("CS202", "Operating Systems", "B.Tech CSE", 4, 4),
    ("CS203", "Database Management Systems", "B.Tech CSE", 4, 4),
    ("EC201", "Digital Electronics", "B.Tech ECE", 4, 4),
    ("EC202", "Signals and Systems", "B.Tech ECE", 4, 4),
    ("EC203", "Microprocessors", "B.Tech ECE", 4, 3),
]

POLICY_RULES = [
    (
        "min_attendance_pct",
        75.0,
        "2024-07-01",
        "ACAD-REG-2024",
        "Minimum attendance percentage required to appear in end-semester examinations.",
    ),
    (
        "min_placement_cgpa",
        6.5,
        "2024-07-01",
        "PLACE-POL-2024",
        "Minimum CGPA required to register for campus placement drives.",
    ),
    (
        "max_placement_backlogs",
        0.0,
        "2024-07-01",
        "PLACE-POL-2024",
        "Maximum active backlogs allowed for campus placement eligibility.",
    ),
]

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Neha", "Kabir", "Ishita",
    "Aditya", "Sneha", "Karan", "Meera", "Siddharth", "Pooja", "Arjun", "Divya",
    "Nikhil", "Riya", "Varun", "Tanya", "Manav", "Shreya", "Dev", "Aditi", "Yash",
]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Mehta", "Nair", "Kapoor", "Patel", "Singh",
    "Joshi", "Iyer", "Malhotra", "Kulkarni",
]


def _build_synthetic_records() -> tuple[list[tuple], list[tuple], list[tuple]]:
    """Build 25 synthetic students with deliberate boundary and failure edge cases."""
    rng = random.Random(42)

    # Hand-crafted edge-case students first
    students = [
        ("S1001", "Aarav Sharma", "B.Tech CSE", 2024, 4, 7.80, 0),   # Exact 75% boundary in CS201
        ("S1002", "Ananya Verma", "B.Tech CSE", 2024, 4, 6.45, 1),   # Just below 6.5 CGPA & 1 backlog
        ("S1003", "Rohan Gupta", "B.Tech CSE", 2023, 6, 5.90, 2),    # Detained & multiple backlogs
        ("S1004", "Priya Mehta", "B.Tech ECE", 2024, 4, 9.10, 0),    # Top performer
        ("S1005", "Vikram Nair", "B.Tech ECE", 2023, 6, 6.50, 0),    # Exact 6.50 placement CGPA cutoff
    ]

    attendance = [
        # S1001: 75.0% exact in CS201, 65.0% in CS202
        ("S1001", "CS201", 40, 30),
        ("S1001", "CS202", 40, 26),
        ("S1001", "CS203", 40, 35),
        # S1002: 72.5% (1 class below 75%) in CS201, 80% in CS202
        ("S1002", "CS201", 40, 29),
        ("S1002", "CS202", 40, 32),
        ("S1002", "CS203", 40, 34),
        # S1003: 50% detained in CS201
        ("S1003", "CS201", 40, 20),
        ("S1003", "CS202", 40, 28),
        ("S1003", "CS203", 40, 31),
        # S1004: high attendance in ECE
        ("S1004", "EC201", 40, 38),
        ("S1004", "EC202", 40, 37),
        ("S1004", "EC203", 30, 28),
        # S1005: exact 75% in EC201
        ("S1005", "EC201", 40, 30),
        ("S1005", "EC202", 40, 33),
        ("S1005", "EC203", 30, 24),
    ]

    results = [
        ("S1001", "CS201", "2026-MAY", "REGULAR", 76, 100, "PASS"),
        ("S1001", "CS202", "2026-MAY", "REGULAR", 68, 100, "PASS"),
        ("S1002", "CS201", "2026-MAY", "REGULAR", 62, 100, "PASS"),
        ("S1002", "CS202", "2026-MAY", "REGULAR", 38, 100, "FAIL"),  # Just below 40 pass mark
        ("S1003", "CS201", "2026-MAY", "REGULAR", 0, 100, "DETAINED"),
        ("S1003", "CS202", "2026-MAY", "REGULAR", 34, 100, "FAIL"),
        ("S1003", "CS203", "2026-MAY", "REGULAR", 0, 100, "ABSENT"),
        ("S1004", "EC201", "2026-MAY", "REGULAR", 92, 100, "PASS"),
        ("S1004", "EC202", "2026-MAY", "REGULAR", 88, 100, "PASS"),
        ("S1005", "EC201", "2026-MAY", "REGULAR", 64, 100, "PASS"),
    ]

    for idx in range(6, 26):
        sid = f"S{1000 + idx}"
        name = f"{FIRST_NAMES[(idx - 1) % len(FIRST_NAMES)]} {LAST_NAMES[(idx - 1) % len(LAST_NAMES)]}"
        programme = "B.Tech CSE" if idx % 2 == 0 else "B.Tech ECE"
        batch_year = 2024 if idx % 3 != 0 else 2023
        semester = 4 if batch_year == 2024 else 6
        backlogs = 0 if idx % 5 != 0 else 1
        cgpa = round(rng.uniform(5.8 if backlogs else 6.6, 9.4), 2)
        students.append((sid, name, programme, batch_year, semester, cgpa, backlogs))

        prog_courses = [c[0] for c in COURSES if c[2] == programme]
        for c_idx, course_code in enumerate(prog_courses):
            held = 40 if c_idx < 2 else 30
            attended = rng.randint(int(held * 0.65), held)
            attendance.append((sid, course_code, held, attended))

            if c_idx == 0 and backlogs > 0:
                marks, status = rng.randint(25, 39), "FAIL"
            else:
                marks, status = rng.randint(52, 94), "PASS"
            results.append((sid, course_code, "2026-MAY", "REGULAR", marks, 100, status))

    return students, attendance, results


def seed_database(db_path: str | Path | None = None, reset: bool = True) -> Path:
    """Create the SQLite schema and insert synthetic student and policy rule data."""
    target = Path(db_path or settings.sqlite_db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(SCHEMA_SQL)
        if reset:
            for table in ("chat_history", "attendance", "results", "courses", "students", "policy_rules"):
                conn.execute(f"DELETE FROM {table}")

        students, attendance, results = _build_synthetic_records()
        conn.executemany(
            "INSERT OR REPLACE INTO students VALUES (?, ?, ?, ?, ?, ?, ?)",
            students,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO courses VALUES (?, ?, ?, ?, ?)",
            COURSES,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO attendance VALUES (?, ?, ?, ?)",
            attendance,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?)",
            results,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO policy_rules VALUES (?, ?, ?, ?, ?)",
            POLICY_RULES,
        )
        conn.commit()
    finally:
        conn.close()

    return target


if __name__ == "__main__":
    path = seed_database(reset=True)
    print(f"Seeded synthetic database at: {path}")
