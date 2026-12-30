import os
from typing import Any

import requests
import streamlit as st
import extra_streamlit_components as stx

AUTH_API_URL = os.getenv("AUTH_API_URL", "http://localhost:8083")
REQUEST_TIMEOUT = 10
AUTH_COOKIE = "rag_auth_token"
AUTH_QUERY_PARAM = "auth_token"


def _cookie_manager() -> stx.CookieManager:
    manager = st.session_state.get("_auth_cookie_manager")
    if manager is None:
        manager = stx.CookieManager(key="auth-cookie-manager")
        st.session_state["_auth_cookie_manager"] = manager
    return manager


def _extract_token(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None

    for field in ("token", "accessToken", "jwt", "access_token"):
        value = data.get(field)
        if isinstance(value, str) and value:
            return value

    return None


def login(username: str, password: str) -> tuple[bool, str]:
    try:
        response = requests.post(
            f"{AUTH_API_URL}/api/auth/login",
            json={"username": username, "password": password},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as error:
        return False, f"Could not reach the authentication service: {error}"

    if not response.ok:
        return False, _response_message(response, "Login failed")

    try:
        data = response.json()
    except ValueError:
        return False, "The authentication service returned an invalid response"

    token = _extract_token(data)
    if not token:
        return False, "Login succeeded but no JWT was returned"

    st.session_state.auth_token = token
    st.session_state.auth_user = data.get("user", username)
    st.query_params[AUTH_QUERY_PARAM] = token
    _cookie_manager().set(AUTH_COOKIE, token)
    return True, ""


def register(
    username: str,
    password: str,
    email: str,
    first_name: str,
    last_name: str,
) -> tuple[bool, str]:
    try:
        response = requests.post(
            f"{AUTH_API_URL}/api/auth/register",
            json={
                "username": username,
                "password": password,
                "email": email,
                "firstName": first_name,
                "lastName": last_name,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as error:
        return False, f"Could not reach the authentication service: {error}"

    if not response.ok:
        return False, _response_message(response, "Registration failed")

    return True, ""


def is_authenticated() -> bool:
    if st.session_state.get("auth_token"):
        return True

    token = st.query_params.get(AUTH_QUERY_PARAM) or _cookie_manager().get(AUTH_COOKIE)
    if token:
        st.session_state.auth_token = token
        return True

    return False


def logout() -> None:
    st.session_state.pop("auth_token", None)
    st.session_state.pop("auth_user", None)
    st.query_params.clear()
    _cookie_manager().delete(AUTH_COOKIE)


def _response_message(response: requests.Response, fallback: str) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            message = data.get("message") or data.get("error")
            if message:
                return str(message)
    except ValueError:
        pass

    return response.text or fallback
