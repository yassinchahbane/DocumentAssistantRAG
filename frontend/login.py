import streamlit as st

from auth import login


def render_login() -> None:
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", type="primary")

    if submitted:
        if not username or not password:
            st.error("Enter your username and password.")
            return

        with st.spinner("Signing in..."):
            success, message = login(username, password)

        if success:
            st.success("Login successful.")
        else:
            st.error(message)
