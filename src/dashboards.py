"""Role-based Login/Register pages and Student, Faculty, and Admin Dashboards."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEVELOPER_CREDIT,
    MODULES_BLUEPRINT,
    PASS_SCORE_THRESHOLD,
)
from src.database import DatabaseManager


def render_branding_header() -> None:
    st.markdown(
        f"""
        <div style="border-bottom: 2px solid #1B4F72; padding: 8px 0 12px 0; margin-bottom: 16px;">
            <h2 style="margin: 0; color: #1B4F72;">{APP_TITLE}</h2>
            <p style="margin: 4px 0 0 0; color: #4A5568; font-size: 0.95rem;">{APP_SUBTITLE}</p>
            <p style="margin: 4px 0 0 0; color: #154360; font-weight: 700; font-size: 0.92rem;">{DEVELOPER_CREDIT}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown("---")
    st.caption(f"{DEVELOPER_CREDIT} | CDAC PGCP-AI NLP & Computer Vision Virtual Simulation Platform")


def render_login_page(db: DatabaseManager) -> None:
    render_branding_header()

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        tab_login, tab_reg = st.tabs(["Sign In (Student / Faculty / Admin)", "New Student Registration"])

        with tab_login:
            role_choice = st.selectbox(
                "Select Your Role",
                ["student", "faculty", "admin"],
                format_func=lambda r: {"student": "Student", "faculty": "Faculty / Trainer", "admin": "Administrator"}[r],
                key="login_role",
            )
            username = st.text_input("Username", placeholder="e.g., student1 / faculty / admin", key="login_user")
            password = st.text_input("Password", type="password", placeholder="Enter password", key="login_pwd")

            if st.button("Sign In", type="primary", width="stretch", key="login_submit"):
                ok, msg, user_obj = db.authenticate(username, password, expected_role=role_choice)
                if ok and user_obj:
                    st.session_state["auth_user"] = user_obj
                    st.success(f"Welcome, {user_obj['full_name']}!")
                    st.rerun()
                else:
                    st.error(msg)

        with tab_reg:
            st.caption("Students can self-register below. Faculty and Admin accounts are managed by the Administrator.")
            r_user = st.text_input("Choose Username", placeholder="e.g., rohan_pgcp", key="reg_user")
            r_name = st.text_input("Full Name", placeholder="Your full name", key="reg_name")
            r_email = st.text_input("Email Address", placeholder="name@example.com", key="reg_email")
            r_batch = st.text_input("Batch / Cohort", value="PGCP-AI Aug 2026", key="reg_batch")
            r_pwd = st.text_input("Create Password", type="password", key="reg_pwd")
            if st.button("Create Student Account", type="primary", width="stretch", key="reg_submit"):
                ok, msg = db.create_user(r_user, r_name, r_email, "student", r_pwd, r_batch)
                if ok:
                    st.success(f"{msg} You can now sign in under the Student role.")
                else:
                    st.error(msg)

    with col_right:
        st.markdown("### Platform Highlights")
        st.markdown(
            """
            - **11 Hands-On Modules** mapping all **20 CDAC PGCP-AI Sessions** (7 NLP + 4 Computer Vision).
            - **Interactive Parameter Labs:** Type text, upload `.txt`/`.csv`/`.pdf`/`.docx` documents or `.jpg`/`.png` images, tune hyperparameters live, and observe immediate results.
            - **Learning Takeaways & Quick 5 MCQs:** Randomized answer choices with **no preselected default** and instant explanations.
            - **Cloud Database Persistence:** Native Supabase PostgreSQL integration with automatic local SQLite fallback.
            """
        )
        health = db.get_health()
        st.info(f"**Database Engine:** `{health['backend'].upper()}`\n\n{health['status_message']}")
        with st.expander("Demo Credentials (Change via Admin Panel in Production)"):
            st.markdown(
                """
                | Role | Username | Default Password |
                | :--- | :--- | :--- |
                | **Student** | `student1` | `student@123` |
                | **Faculty** | `faculty` | `faculty@123` |
                | **Admin** | `admin` | `admin@123` |
                """
            )

    render_footer()


def render_student_overview(db: DatabaseManager, user: Dict[str, Any]) -> None:
    st.subheader(f"Welcome, {user['full_name']} ({user.get('batch', 'PGCP-AI')})")
    prog_list = db.get_user_progress(user["username"])
    prog_map = {int(r["module_id"]): r for r in prog_list}

    passed_cnt = sum(1 for r in prog_list if r.get("quiz_passed"))
    takeaway_cnt = sum(1 for r in prog_list if (r.get("learning_takeaway") or "").strip())
    total_score = sum(int(r.get("quiz_score", 0)) for r in prog_list)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modules Passed (>=3/5)", f"{passed_cnt} / 11")
    c2.metric("Takeaways Submitted", f"{takeaway_cnt} / 11")
    c3.metric("Cumulative MCQ Score", f"{total_score} / 55")
    c4.metric("Completion %", f"{round(passed_cnt / 11 * 100, 1)}%")

    st.markdown("### 11-Module Syllabus Blueprint & Your Live Status")
    rows = []
    for m in MODULES_BLUEPRINT:
        rec = prog_map.get(m["id"], {})
        rows.append(
            {
                "Module": f"M{m['id']}",
                "Track": m["track"],
                "Title": m["title"].split(": ", 1)[-1],
                "Syllabus Sessions": m["sessions"],
                "Takeaway": "Saved" if (rec.get("learning_takeaway") or "").strip() else "Pending",
                "Best MCQ Score": f"{rec.get('quiz_score', 0)}/5" if rec.get("quiz_attempts", 0) > 0 else "Not Attempted",
                "Status": "Passed" if rec.get("quiz_passed") else ("Attempted" if rec.get("quiz_attempts", 0) > 0 else "Pending"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")
    st.caption("Select any module from the left sidebar to study Theory, follow the Practical Guide, run the Live Lab, and submit your Takeaway + 5 MCQs.")


def render_faculty_dashboard(db: DatabaseManager) -> None:
    st.header("Faculty Analytics & Assessment Dashboard")
    students = db.list_users(role="student")
    all_prog = db.list_all_progress()

    prog_df = pd.DataFrame(all_prog) if all_prog else pd.DataFrame(
        columns=["username", "module_id", "learning_takeaway", "quiz_score", "quiz_total", "quiz_attempts", "quiz_passed", "updated_at"]
    )
    stud_df = pd.DataFrame(students) if students else pd.DataFrame(columns=["username", "full_name", "email", "batch"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered Students", len(students))
    c2.metric("Total Module Records", len(prog_df))
    avg_sc = round(float(prog_df["quiz_score"].mean()), 2) if not prog_df.empty else 0.0
    c3.metric("Avg Quiz Score (out of 5)", avg_sc)
    pass_rate = round(float(prog_df["quiz_passed"].mean() * 100), 1) if not prog_df.empty else 0.0
    c4.metric("Quiz Pass Rate", f"{pass_rate}%")

    st.markdown("---")
    threshold = st.slider("Fast vs. Needs-Support Learner Threshold (Avg Score / 5)", 1.0, 5.0, float(PASS_SCORE_THRESHOLD), 0.5, key="fac_thr")

    summary_rows = []
    for s in students:
        u = s["username"]
        sub = prog_df[prog_df["username"] == u] if not prog_df.empty else pd.DataFrame()
        attempted = len(sub[sub["quiz_attempts"] > 0]) if not sub.empty else 0
        passed = int(sub["quiz_passed"].sum()) if not sub.empty else 0
        takeaways = int(sub["learning_takeaway"].fillna("").str.strip().ne("").sum()) if not sub.empty else 0
        total_pts = int(sub["quiz_score"].sum()) if not sub.empty else 0
        avg_u = round(total_pts / attempted, 2) if attempted > 0 else 0.0
        tier = "Fast Learner" if (attempted > 0 and avg_u >= threshold + 1.0) else ("On Track" if avg_u >= threshold else "Needs Support")
        summary_rows.append(
            {
                "Username": u,
                "Full Name": s["full_name"],
                "Batch": s.get("batch", ""),
                "Modules Passed": f"{passed}/11",
                "Takeaways": f"{takeaways}/11",
                "Total Score": f"{total_pts}/55",
                "Avg Score": avg_u,
                "Learner Category": tier,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    st.subheader("Student Performance Summary")
    st.dataframe(sum_df, width="stretch")
    if not sum_df.empty:
        st.download_button(
            "Export Student Summary CSV",
            data=sum_df.to_csv(index=False),
            file_name="pgcp_ai_student_summary.csv",
            mime="text/csv",
        )

    st.subheader("Learning Takeaways & Per-Module Logs")
    mod_filter = st.selectbox("Filter by Module", ["All Modules"] + [f"Module {m['id']}" for m in MODULES_BLUEPRINT], key="fac_mod_f")
    view_df = prog_df.copy()
    if mod_filter != "All Modules" and not view_df.empty:
        mid = int(mod_filter.split()[1])
        view_df = view_df[view_df["module_id"] == mid]

    if not view_df.empty and not stud_df.empty:
        view_df = view_df.merge(stud_df[["username", "full_name", "batch"]], on="username", how="left")
    st.dataframe(
        view_df[["username", "full_name", "module_id", "quiz_score", "quiz_attempts", "quiz_passed", "learning_takeaway", "updated_at"]]
        if not view_df.empty and "full_name" in view_df.columns
        else view_df,
        width="stretch",
    )
    if not view_df.empty:
        st.download_button(
            "Export Full Progress & Takeaways CSV",
            data=view_df.to_csv(index=False),
            file_name="pgcp_ai_full_progress_takeaways.csv",
            mime="text/csv",
        )


def render_admin_dashboard(db: DatabaseManager) -> None:
    st.header("Administrator Control Panel")
    health = db.get_health()
    c1, c2, c3 = st.columns(3)
    c1.metric("Active DB Backend", health["backend"].upper())
    c2.metric("Total Users", health["users_count"])
    c3.metric("Saved Progress Records", health["progress_records"])
    st.info(health["status_message"])

    t1, t2, t3 = st.tabs(["Manage Users", "Bulk CSV Onboarding", "Reset / Delete Accounts"])
    with t1:
        st.subheader("Create Individual User (Student / Faculty / Admin)")
        col1, col2 = st.columns(2)
        u = col1.text_input("Username", key="adm_u")
        fn = col2.text_input("Full Name", key="adm_fn")
        em = col1.text_input("Email", key="adm_em")
        rl = col2.selectbox("Role", ["student", "faculty", "admin"], key="adm_rl")
        bt = col1.text_input("Batch", value="PGCP-AI Aug 2026", key="adm_bt")
        pw = col2.text_input("Password", type="password", key="adm_pw")
        if st.button("Add User", type="primary", key="adm_add_btn"):
            ok, msg = db.create_user(u, fn, em, rl, pw, bt)
            st.success(msg) if ok else st.error(msg)

        st.subheader("All Registered Accounts")
        users = db.list_users()
        st.dataframe(pd.DataFrame(users), width="stretch")

    with t2:
        st.caption("Upload a CSV with headers: `username,full_name,email,role,password,batch` (leave `password` blank to auto-set `<firstname>@123`).")
        sample_csv = "username,full_name,email,role,password,batch\narjun_k,Arjun Kulkarni,arjun@cdac.in,student,,PGCP-AI Aug 2026\nmeera_s,Meera Shah,meera@cdac.in,student,,PGCP-AI Aug 2026\n"
        st.download_button("Download Sample Bulk CSV Template", data=sample_csv, file_name="bulk_users_template.csv", mime="text/csv")
        csv_file = st.file_uploader("Upload Users CSV", type=["csv"], key="adm_bulk_csv")
        if csv_file is not None and st.button("Import CSV Users", type="primary", key="adm_bulk_btn"):
            created, skipped, msgs = db.bulk_import_users_csv(csv_file.getvalue().decode("utf-8", errors="replace"))
            st.success(f"Bulk import completed: **{created}** created, **{skipped}** skipped.")
            if msgs:
                st.warning("\n".join(msgs[:15]))

    with t3:
        users = db.list_users()
        usernames = [x["username"] for x in users]
        target = st.selectbox("Select Account", usernames, key="adm_target")
        new_pw = st.text_input("New Password", type="password", key="adm_new_pw")
        ca, cb = st.columns(2)
        if ca.button("Reset Password", key="adm_reset_btn"):
            ok, msg = db.reset_password(target, new_pw)
            st.success(msg) if ok else st.error(msg)
        if cb.button("Delete Selected Account", key="adm_del_btn"):
            ok, msg = db.delete_user(target)
            st.success(msg) if ok else st.error(msg)
