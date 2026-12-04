"""Main Streamlit entry point for the CDAC PGCP-AI NLP & Computer Vision Simulation Platform.
Developed by Dr. Rohan Borgalli, AI Trainer and Consultant.
"""

from __future__ import annotations

import streamlit as st

from src.config import APP_TITLE, DEVELOPER_CREDIT, MODULES_BLUEPRINT
from src.dashboards import (
    render_admin_dashboard,
    render_branding_header,
    render_faculty_dashboard,
    render_footer,
    render_login_page,
    render_student_overview,
)
from src.database import DatabaseManager
from src.modules_ui import render_module_page
from src.utils import ensure_nltk_resources

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def init_resources():
    ensure_nltk_resources()
    return DatabaseManager()


def main() -> None:
    db = init_resources()

    user = st.session_state.get("auth_user")
    if not user:
        render_login_page(db)
        return

    render_branding_header()

    with st.sidebar:
        st.markdown(f"### {user['full_name']}")
        st.caption(f"Role: **{user['role'].title()}** | User: `{user['username']}`")
        st.caption(f"DB Backend: `{db.backend.upper()}`")
        st.markdown("---")

        nav_options = ["Course Overview & Progress"]
        if user["role"] in ("faculty", "admin"):
            nav_options.append("Faculty Analytics Dashboard")
        if user["role"] == "admin":
            nav_options.append("Admin Control Panel")

        nav_options.extend([f"M{m['id']}: {m['title'].split(': ', 1)[-1]}" for m in MODULES_BLUEPRINT])

        choice = st.radio("Navigation", nav_options, key="main_sidebar_nav")

        st.markdown("---")
        st.caption(DEVELOPER_CREDIT)
        if st.button("Sign Out", width="stretch", key="sign_out_btn"):
            st.session_state.pop("auth_user", None)
            st.rerun()

    if choice == "Course Overview & Progress":
        render_student_overview(db, user)
    elif choice == "Faculty Analytics Dashboard":
        render_faculty_dashboard(db)
    elif choice == "Admin Control Panel":
        render_admin_dashboard(db)
    else:
        mod_id = int(choice.split(":")[0].replace("M", ""))
        render_module_page(db, user, mod_id)

    render_footer()


if __name__ == "__main__":
    main()
