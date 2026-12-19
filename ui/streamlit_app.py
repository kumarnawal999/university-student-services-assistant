"""Streamlit web UI for the University Student Services Assistant."""

from datetime import date
import os
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="University Student Services Assistant",
    page_icon="🎓",
    layout="wide",
)


def fetch_json(endpoint: str, default=None, headers: dict[str, str] | None = None):
    """Fetch JSON from FastAPI safely without stalling the UI."""
    try:
        resp = requests.get(f"{API_URL}{endpoint}", headers=headers or {}, timeout=4)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return default


def build_chat_headers(selected_role: str, admin_headers: dict[str, str]) -> dict[str, str]:
    """Build session identity headers for /ask and /chats."""
    if selected_role == "ADMIN" and admin_headers:
        return admin_headers
    if selected_role not in {"GUEST", "ADMIN"}:
        return {"X-Student-Id": selected_role}
    return {}


def parse_error(resp: requests.Response) -> str:
    """Extract a readable error message from a failed FastAPI response."""
    try:
        return str(resp.json().get("detail", resp.text))
    except ValueError:
        return resp.text


def render_trace(meta: dict) -> None:
    """Display answer_type, citations, precedence notes, and tool outputs."""
    answer_type = meta.get("answer_type", "unknown")
    latency = meta.get("latency_ms", 0)
    st.caption(f"Type: `{answer_type}` | Date: `{meta.get('as_of_date', '')}` | Latency: `{latency} ms`")

    with st.expander("Citations, Tools & Precedence Trace"):
        notes = meta.get("superseded_notes") or []
        if notes:
            st.markdown("**Policy Precedence Notes**")
            for note in notes:
                st.info(note)

        citations = meta.get("citations") or []
        if citations:
            st.markdown("**Cited Sources**")
            for c in citations:
                st.markdown(
                    f"- **{c['doc_name']}** (`{c['doc_id']}`) — Page {c['page']} | "
                    f"Level {c['authority_level']} | Effective `{c['effective_date']}`"
                )
                if c.get("snippet"):
                    st.caption(f"> {c['snippet']}")

        tools_used = meta.get("tools_used") or []
        if tools_used:
            st.markdown("**Deterministic SQLite Tools Invoked**")
            for t in tools_used:
                st.json({"tool": t["tool_name"], "args": t["arguments"], "result": t["result"]})

        if not notes and not citations and not tools_used:
            st.write("No external documents or database tools were used for this response.")


def render_chat(
    selected_role: str,
    as_of: date,
    admin_headers: dict[str, str],
    backend_up: bool,
) -> None:
    """Render the main student/policy Q&A chat window backed by per-user SQLite history."""
    chat_headers = build_chat_headers(selected_role, admin_headers)
    history = fetch_json("/chats", default=[], headers=chat_headers) if backend_up else []

    if not history:
        st.info(f"No saved messages yet for `{selected_role}`. Ask a question below to start.")

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                render_trace(msg["meta"])

    prompt = st.chat_input("Ask about university policies, your attendance, CGPA, or exam eligibility...")

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking policies and records..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/ask",
                        json={"question": prompt, "as_of_date": as_of.isoformat()},
                        headers=chat_headers,
                        timeout=60,
                    )
                    if resp.ok:
                        st.rerun()
                    else:
                        st.error(f"API Error ({resp.status_code}): {parse_error(resp)}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI backend at {API_URL}: {exc}")


def render_admin_portal(students: list[dict], admin_headers: dict[str, str], backend_up: bool) -> None:
    """Render Admin-only document upload, student management, attendance, and rules."""
    st.subheader("Upload & Index Policy Document")
    if st.session_state.get("last_ingest_msg"):
        st.success(st.session_state.pop("last_ingest_msg"))

    with st.form("admin_ingest_form", clear_on_submit=False):
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            uploaded_file = st.file_uploader("Choose PDF, TXT, or MD", type=["pdf", "txt", "md"])
            doc_id = st.text_input("Document ID", placeholder="e.g. CIRC-2026-08")
            doc_name = st.text_input("Document Title", placeholder="e.g. Attendance Circular 2026")
        with u_col2:
            authority_level = st.selectbox(
                "Authority Level",
                options=[1, 2, 3],
                format_func=lambda lvl: {
                    1: "1 — Official Regulation / Circular (Highest)",
                    2: "2 — Department Notice",
                    3: "3 — Handbook / FAQ (Lowest)",
                }[lvl],
            )
            effective_date = st.date_input("Effective From", value=date.today())
            supersedes = st.text_input("Supersedes Doc ID (optional)", placeholder="e.g. ACAD-REG-2024")

        submitted = st.form_submit_button("Upload & Ingest Document")

        if submitted:
            if not backend_up:
                st.error("FastAPI backend is offline. Start FastAPI first.")
            elif not uploaded_file or not doc_id.strip() or not doc_name.strip():
                st.warning("Please choose a file and enter both Document ID and Document Title.")
            else:
                with st.spinner("Uploading and indexing document (scanned PDFs run OCR automatically—this may take 15–60s)..."):
                    try:
                        resp = requests.post(
                            f"{API_URL}/ingest",
                            files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                            data={
                                "doc_id": doc_id.strip(),
                                "doc_name": doc_name.strip(),
                                "authority_level": str(authority_level),
                                "effective_date": effective_date.isoformat(),
                                "supersedes": supersedes.strip(),
                            },
                            headers=admin_headers,
                            timeout=300,
                        )
                        if resp.ok:
                            res = resp.json()
                            st.session_state.last_ingest_msg = (
                                f"Indexed `{res['doc_id']}` ({res['doc_name']}): "
                                f"{res['pages_processed']} pages, {res['chunks_indexed']} chunks."
                            )
                            st.rerun()
                        else:
                            st.error(f"Upload failed ({resp.status_code}): {parse_error(resp)}")
                    except requests.RequestException as exc:
                        st.error(f"Could not reach backend: {exc}")

    st.divider()
    st.subheader("Student Records Management")
    col_add, col_edit = st.columns(2)

    with col_add:
        st.markdown("#### Add New Student")
        with st.form("add_student_form", clear_on_submit=True):
            new_id = st.text_input("Student ID", placeholder="e.g. S1026")
            new_name = st.text_input("Full Name", placeholder="e.g. Kabir Kapoor")
            new_prog = st.selectbox("Programme", options=["B.Tech CSE", "B.Tech ECE", "B.Tech IT", "M.Tech"])
            new_batch = st.number_input("Batch Year", min_value=2000, max_value=2100, value=2024, step=1)
            new_sem = st.number_input("Current Semester", min_value=1, max_value=10, value=4, step=1)
            new_cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.05)
            new_backlogs = st.number_input("Active Backlogs", min_value=0, max_value=20, value=0, step=1)
            if st.form_submit_button("Create Student"):
                try:
                    resp = requests.post(
                        f"{API_URL}/admin/students",
                        json={
                            "student_id": new_id.strip().upper(),
                            "full_name": new_name.strip(),
                            "programme": new_prog,
                            "batch_year": int(new_batch),
                            "current_semester": int(new_sem),
                            "cgpa": float(new_cgpa),
                            "active_backlogs": int(new_backlogs),
                        },
                        headers=admin_headers,
                        timeout=15,
                    )
                    if resp.ok:
                        st.success(f"Added student `{resp.json()['student_id']}`.")
                        st.rerun()
                    else:
                        st.error(parse_error(resp))
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")

    with col_edit:
        st.markdown("#### Update Student CGPA / Backlogs")
        if not students:
            st.info("No students found in database.")
        else:
            by_id = {s["student_id"]: s for s in students}
            edit_sid = st.selectbox(
                "Select Student to Edit",
                options=list(by_id.keys()),
                format_func=lambda sid: f"{sid} — {by_id[sid]['full_name']} (CGPA: {by_id[sid]['cgpa']})",
            )
            current = by_id[edit_sid]
            with st.form("update_student_form"):
                upd_cgpa = st.number_input(
                    "CGPA", min_value=0.0, max_value=10.0, value=float(current["cgpa"]), step=0.05
                )
                upd_backlogs = st.number_input(
                    "Active Backlogs", min_value=0, max_value=20, value=int(current["active_backlogs"]), step=1
                )
                upd_sem = st.number_input(
                    "Current Semester", min_value=1, max_value=10, value=int(current["current_semester"]), step=1
                )
                if st.form_submit_button("Save Student Record"):
                    try:
                        resp = requests.patch(
                            f"{API_URL}/admin/students/{edit_sid}",
                            json={
                                "cgpa": float(upd_cgpa),
                                "active_backlogs": int(upd_backlogs),
                                "current_semester": int(upd_sem),
                            },
                            headers=admin_headers,
                            timeout=15,
                        )
                        if resp.ok:
                            st.success(f"Updated `{edit_sid}` (CGPA {upd_cgpa:.2f}, backlogs {upd_backlogs}).")
                            st.rerun()
                        else:
                            st.error(parse_error(resp))
                    except requests.RequestException as exc:
                        st.error(f"Request failed: {exc}")

    st.divider()
    col_att, col_rule = st.columns(2)

    with col_att:
        st.markdown("#### Update Course Attendance")
        courses = fetch_json("/courses", default=[]) if backend_up else []
        if students and courses:
            with st.form("attendance_form"):
                att_sid = st.selectbox("Student", options=[s["student_id"] for s in students], key="att_sid")
                att_course = st.selectbox(
                    "Course",
                    options=[c["course_code"] for c in courses],
                    format_func=lambda code: next(
                        (f"{c['course_code']} — {c['course_name']}" for c in courses if c["course_code"] == code),
                        code,
                    ),
                )
                held = st.number_input("Classes Held", min_value=1, max_value=500, value=40, step=1)
                attended = st.number_input("Classes Attended", min_value=0, max_value=500, value=30, step=1)
                if st.form_submit_button("Save Attendance"):
                    try:
                        resp = requests.post(
                            f"{API_URL}/admin/attendance",
                            json={
                                "student_id": att_sid,
                                "course_code": att_course,
                                "classes_held": int(held),
                                "classes_attended": int(attended),
                            },
                            headers=admin_headers,
                            timeout=15,
                        )
                        if resp.ok:
                            r = resp.json()
                            st.success(f"Saved {r['student_id']} {r['course_code']}: {r['attendance_pct']}%.")
                        else:
                            st.error(parse_error(resp))
                    except requests.RequestException as exc:
                        st.error(f"Request failed: {exc}")

    with col_rule:
        st.markdown("#### Active SQLite Policy Rules")
        rules = fetch_json("/rules", default=[]) if backend_up else []
        if rules:
            st.dataframe(rules, use_container_width=True, hide_index=True)
        with st.form("rule_form"):
            r_name = st.selectbox(
                "Rule Name",
                options=["min_attendance_pct", "min_placement_cgpa", "max_placement_backlogs"],
            )
            r_thresh = st.number_input("Threshold Value", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
            r_date = st.date_input("Effective Date", value=date.today(), key="rule_eff")
            r_doc = st.text_input("Source Document ID", placeholder="e.g. CIRC-2026-08")
            if st.form_submit_button("Save Policy Rule"):
                try:
                    resp = requests.post(
                        f"{API_URL}/rules",
                        json={
                            "rule_name": r_name,
                            "threshold": float(r_thresh),
                            "effective_date": r_date.isoformat(),
                            "source_doc": r_doc.strip() or "ADMIN-UPDATE",
                        },
                        headers=admin_headers,
                        timeout=15,
                    )
                    if resp.ok:
                        st.success(f"Saved rule `{r_name}` = {r_thresh}.")
                        st.rerun()
                    else:
                        st.error(parse_error(resp))
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")


# --- Session State for Admin Login ---
if "admin_key" not in st.session_state:
    st.session_state.admin_key = ""
if "admin_verified" not in st.session_state:
    st.session_state.admin_verified = False


# --- Sidebar: Status, Role Login, Indexed Documents ---
with st.sidebar:
    st.header("Session & Controls")

    health = fetch_json("/health")
    backend_up = bool(health)
    if health:
        gemini_ok = "✅ Ready" if health.get("gemini_configured") else "⚠️ Add GEMINI_API_KEY in .env"
        st.success(f"Backend Online | Chunks: {health.get('indexed_chunks', 0)} | Gemini: {gemini_ok}")
    else:
        st.error(f"Backend offline at {API_URL}. Start FastAPI first.")
        if st.button("Retry Connection"):
            st.rerun()

    st.subheader("1. Login Switcher")
    students = fetch_json("/students", default=[]) if backend_up else []
    role_options = ["GUEST", "ADMIN"] + [s["student_id"] for s in students]
    labels = {
        "GUEST": "Guest (Not Logged In)",
        "ADMIN": "Admin (University Staff)",
    }
    for s in students:
        labels[s["student_id"]] = f"{s['student_id']} — {s['full_name']} ({s['programme']})"

    selected_role = st.selectbox(
        "Logged in as",
        options=role_options,
        format_func=lambda rid: labels.get(rid, rid),
    )

    if selected_role != "ADMIN":
        st.session_state.admin_verified = False
    else:
        if not st.session_state.admin_verified:
            with st.form("admin_auth_form"):
                entered_key = st.text_input("Admin Passcode", type="password", placeholder="Enter ADMIN_API_KEY")
                if st.form_submit_button("Unlock Admin"):
                    try:
                        v_resp = requests.get(
                            f"{API_URL}/admin/verify",
                            headers={"X-Admin-Key": entered_key},
                            timeout=10,
                        )
                        if v_resp.ok:
                            st.session_state.admin_key = entered_key
                            st.session_state.admin_verified = True
                            st.rerun()
                        else:
                            st.error(parse_error(v_resp))
                    except requests.RequestException as exc:
                        st.error(f"Could not verify admin key: {exc}")
        else:
            st.success("Admin authenticated")
            if st.button("Lock Admin"):
                st.session_state.admin_key = ""
                st.session_state.admin_verified = False
                st.rerun()

    as_of = st.date_input("Query Date (as_of_date)", value=date.today())

    is_admin = selected_role == "ADMIN" and st.session_state.admin_verified
    admin_headers = {"X-Admin-Key": st.session_state.admin_key} if is_admin else {}
    chat_headers = build_chat_headers(selected_role, admin_headers)

    if backend_up and st.button("Clear My Chat History"):
        requests.delete(f"{API_URL}/chats", headers=chat_headers, timeout=5)
        st.rerun()

    st.divider()
    st.subheader("2. Indexed Documents")
    if is_admin:
        st.caption("Upload new documents in the **Admin Portal** tab.")
    else:
        st.caption("Document uploads and deletions require **Admin** login.")

    sources = fetch_json("/sources", default=[]) if backend_up else []
    if not sources:
        st.caption("No policy documents ingested yet.")
    else:
        for doc in sources:
            if is_admin:
                cols = st.columns([4, 1])
                cols[0].markdown(
                    f"**{doc['doc_id']}** ({doc['chunks']} chunks)  \n"
                    f"Lvl {doc['authority_level']} | {doc['effective_date']}"
                )
                if cols[1].button("🗑️", key=f"del_{doc['doc_id']}", help=f"Delete {doc['doc_id']}"):
                    with st.spinner(f"Deleting {doc['doc_id']}..."):
                        requests.delete(
                            f"{API_URL}/sources/{doc['doc_id']}",
                            headers=admin_headers,
                            timeout=10,
                        )
                        st.rerun()
            else:
                st.markdown(
                    f"**{doc['doc_name']}** (`{doc['doc_id']}`, {doc['chunks']} chunks)  \n"
                    f"Lvl {doc['authority_level']} | Effective `{doc['effective_date']}`"
                )


# --- Main Content ---
st.title("🎓 University Student Services Assistant")
st.caption(
    "Grounded policy answers with citations, conflict resolution, and deterministic SQLite eligibility checks."
)

if is_admin:
    tab_admin, tab_chat = st.tabs(["🛠️ Admin Portal (Upload & Students)", "💬 Chat Assistant"])
    with tab_admin:
        render_admin_portal(students, admin_headers, backend_up)
    with tab_chat:
        render_chat(selected_role, as_of, admin_headers, backend_up)
else:
    render_chat(selected_role, as_of, admin_headers, backend_up)
