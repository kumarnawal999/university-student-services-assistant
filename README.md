# AI-Powered University Student Services Assistant

A grounded, privacy-safe university assistant built with **FastAPI**, **Streamlit**, **Google AI Studio (Gemini)**, **ChromaDB**, and **SQLite**.

It answers university policy questions with page-level citations, automatically resolves conflicting circulars using authority and effective-date metadata, and answers personal eligibility questions using deterministic Python tools over SQLite.

---

## Architecture

```text
Streamlit UI (Student Login Switcher + Chat + Live PDF Upload + Citations Panel)
       │
       ▼  POST /ask  (Header: X-Student-Id)
FastAPI Backend
  ├─ 1. Auth & Privacy Pre-Check (guardrails.py)
  ├─ 2. ChromaDB Retrieval + Authority/Date Precedence Resolver (retrieval.py)
  ├─ 3. Google Gemini LLM + Deterministic SQLite Tools (agent.py + tools.py)
  └─ 4. Structured Response (answer, answer_type, citations, tools_used)
```

---

## Quick Start

### 1. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google AI Studio API key:
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-3.5-flash-lite
ADMIN_API_KEY=admin123
```

### 2. Initialize the Synthetic Student Database
```powershell
.venv\Scripts\python.exe -m scripts.seed_db
```
This creates `data/university.db` with 25 synthetic students (`S1001`–`S1025`), 6 courses, attendance/exam records, and active `policy_rules`.

### 3. Run the FastAPI Backend
```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload
```

### 4. Run the Streamlit UI (in a second terminal)
```powershell
.venv\Scripts\streamlit.exe run ui/streamlit_app.py
```
Open `http://localhost:8501` in your browser.

---

## Admin Role: Uploading Documents & Managing Students
Document ingestion, document deletion, policy-rule updates, and student record management are restricted to **Admin** login (`X-Admin-Key` verified against `ADMIN_API_KEY` in `.env`):
1. In the Streamlit sidebar, select **Admin (University Staff)** and enter your `ADMIN_API_KEY` (default in `.env.example`: `admin123`).
2. Once unlocked:
   - Use **2. Upload Policy Document** in the sidebar to upload `.pdf`, `.txt`, or `.md` files (with `doc_id`, title, authority level `1–3`, effective date, and optional `supersedes`), or delete indexed documents.
   - Open the **Admin Portal** tab to **add new students**, **update CGPA / backlogs / semester**, **update course attendance**, or update active SQLite `policy_rules`.

*(You can also batch-ingest from `data/docs/` using `data/docs/docs_meta.json` and `.venv\Scripts\python.exe -m scripts.ingest`.)*

---

## Running Tests & Evaluation

### Unit & API Tests (Offline, no API key required)
```powershell
.venv\Scripts\pytest.exe -v
```

### End-to-End Evaluation (Requires running FastAPI + `GEMINI_API_KEY` + ingested PDFs)
```powershell
.venv\Scripts\python.exe -m scripts.eval
```
