import streamlit as st

from auth import register


def render_register() -> None:
    with st.form("register_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        confirm_password = st.text_input("Confirm password", type="password")
        email = st.text_input("Email")
        first_name = st.text_input("First name")
        last_name = st.text_input("Last name")
        submitted = st.form_submit_button("Register", type="primary")

    if submitted:
        if not username or not password or not email or not first_name or not last_name:
            st.error("Complete all fields.")
            return
        if password != confirm_password:
            st.error("Passwords do not match.")
            return

        with st.spinner("Creating your account..."):
            success, message = register(
                username,
                password,
                email,
                first_name,
                last_name,
            )

        if success:
            st.success("Registration successful. Open the Login tab to sign in.")
        else:
            st.error(message)
