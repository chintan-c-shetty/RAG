"""Screen 1: log in or sign up."""

from datetime import date

import streamlit as st

from rag_ui import api

_, middle, _ = st.columns([1, 1.2, 1])
with middle:
    st.title("📚 RAG Workbench")
    st.caption("Upload documents, build knowledge bases, and chat with them.")

    try:
        api.health()
    except api.ApiError as exc:
        st.error(str(exc))

    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])

    with login_tab, st.form("login"):
        username = st.text_input("Username or email")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary", use_container_width=True):
            try:
                st.session_state["token"] = api.login(username.strip(), password)
                st.session_state["user"] = api.me()
                st.rerun()
            except api.ApiError as exc:
                st.error(str(exc))

    with signup_tab, st.form("signup"):
        new_username = st.text_input("Username", help="3-50 characters: letters, digits, _ . -")
        email = st.text_input("Email")
        new_password = st.text_input("Password", type="password", help="At least 8 characters")
        dob = st.date_input("Date of birth", value=date(1998, 1, 1), min_value=date(1900, 1, 1), max_value=date.today())
        if st.form_submit_button("Create account", type="primary", use_container_width=True):
            try:
                api.signup(new_username.strip(), email.strip(), new_password, dob.isoformat())
                st.session_state["token"] = api.login(new_username.strip(), new_password)
                st.session_state["user"] = api.me()
                st.rerun()
            except api.ApiError as exc:
                st.error(str(exc))
